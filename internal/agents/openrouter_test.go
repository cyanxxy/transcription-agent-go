package agents

import (
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
)

func openRouterDeps(t *testing.T, model string) (*config.TranscriptionDeps, string) {
	t.Helper()
	d := &config.TranscriptionDeps{
		ModelName: model, OpenRouterAPIKey: "or-secret", TempDir: t.TempDir(),
		LanguageCodes:    []string{"en-US"},
		CustomVocabulary: []string{"Kubernetes", " ", strings.Repeat("x", 101), "Ana de Armas"},
	}
	path := filepath.Join(d.TempDir, "audio.wav")
	if err := os.WriteFile(path, []byte("RIFF-test-audio"), 0o600); err != nil {
		t.Fatal(err)
	}
	return d, path
}

func openRouterResponse(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(body)), Header: make(http.Header)}
}

func TestOpenRouterRequestSendsOnlySupportedParameters(t *testing.T) {
	for _, tc := range []struct {
		model, format string
		timed         bool
	}{
		{config.OpenRouterMicrosoftModel, "verbose_json", true},
		{config.OpenRouterGeminiModel, "verbose_json", false},
		{config.OpenRouterMetaModel, "", false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			d, path := openRouterDeps(t, tc.model)
			client := &http.Client{Transport: speechTransport(func(r *http.Request) (*http.Response, error) {
				defer r.Body.Close()
				if r.URL.String() != openRouterEndpoint || r.Header.Get("Authorization") != "Bearer or-secret" {
					t.Fatalf("wrong endpoint or auth: %s", r.URL)
				}
				if err := r.ParseMultipartForm(1 << 20); err != nil {
					t.Fatal(err)
				}
				defer r.MultipartForm.RemoveAll()
				file, _, err := r.FormFile("file")
				if err != nil {
					t.Fatal(err)
				}
				defer file.Close()
				if data, _ := io.ReadAll(file); string(data) != "RIFF-test-audio" {
					t.Fatalf("wrong audio %q", data)
				}
				form := r.MultipartForm.Value
				if r.FormValue("model") != tc.model || r.FormValue("response_format") != tc.format || r.FormValue("language") != "en" {
					t.Fatalf("form = %v", form)
				}
				if !slices.Equal(form["keyterms[]"], []string{"Kubernetes", "Ana de Armas"}) {
					t.Fatalf("keyterms = %v", form["keyterms[]"])
				}
				wantGranularities, wantDiarize := []string(nil), ""
				if tc.timed {
					wantGranularities, wantDiarize = []string{"word", "segment"}, "true"
				}
				if !slices.Equal(form["timestamp_granularities[]"], wantGranularities) || r.FormValue("diarize") != wantDiarize {
					t.Fatalf("timing parameters = %v", form)
				}
				return openRouterResponse(http.StatusOK, `{"text":"Hello there."}`), nil
			})}
			if _, err := transcribeSpeechUnits(context.Background(), d, path, client); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestOpenRouterParsesWordsSegmentsAndText(t *testing.T) {
	// Words carry timing and speakers; they win over segments.
	units, err := parseOpenRouterUnits(config.OpenRouterMicrosoftModel, []byte(`{"text":"Hello there. Hi.",
		"segments":[{"id":0,"start":0,"end":1.2,"text":"Hello there.","speaker":0}],
		"words":[{"word":"Hi.","start":1.5,"end":1.9,"speaker":1},{"word":"[laughter]","type":"audio_event","start":1.3,"end":1.4},
			{"word":"Hello","start":0.0,"end":0.4,"speaker":0},{"word":"there.","start":0.4,"end":1.2,"speaker":0}]}`))
	if err != nil {
		t.Fatal(err)
	}
	segs, err := segmentsFromUnits(labelSpeakersInOrder(units))
	if err != nil || len(segs) != 2 || segs[0].Text != "Hello there." || segs[0].Speaker != "Speaker 1" || segs[1].Speaker != "Speaker 2" || segs[1].Start == nil || *segs[1].Start != 1.5 {
		t.Fatalf("segments = %+v, %v", segs, err)
	}

	// Bare words take their case and punctuation from the segment text.
	units, err = parseOpenRouterUnits(config.OpenRouterMicrosoftModel, []byte(`{"text":"Hello there. Hi, how are you?",
		"segments":[{"id":0,"start":0,"end":1.2,"text":"Hello there.","speaker":0},{"id":1,"start":1.5,"end":3.1,"text":"Hi, how are you?","speaker":1}],
		"words":[{"word":"hello","start":0.0,"end":0.4},{"word":"there","start":0.4,"end":1.2},
			{"word":"hi","start":1.5,"end":1.8},{"word":"how","start":1.9,"end":2.2},{"word":"are","start":2.2,"end":2.5},{"word":"you","start":2.5,"end":3.1}]}`))
	if err != nil {
		t.Fatal(err)
	}
	segs, err = segmentsFromUnits(labelSpeakersInOrder(units))
	if err != nil || len(units) != 6 || len(segs) != 2 || segs[0].Text != "Hello there." || segs[1].Text != "Hi, how are you?" ||
		segs[1].Speaker != "Speaker 2" || units[3].StartMS != 1900 || units[5].EndMS != 3100 {
		t.Fatalf("units = %+v, segments = %+v, %v", units, segs, err)
	}

	// Timed segments without words become turns.
	units, err = parseOpenRouterUnits(config.OpenRouterGeminiModel, []byte(`{"text":"A. B.","segments":[{"id":1,"start":3.25,"end":4,"text":"B.","speaker":"s2"},{"id":0,"start":0.5,"end":2,"text":"A."}]}`))
	if err != nil || len(units) != 2 || units[0].Text != "A." || units[0].StartMS != 500 || !units[0].Turn || units[0].Untimed || units[1].Speaker != "s2" || units[1].EndMS != 4000 {
		t.Fatalf("units = %+v, %v", units, err)
	}

	// Text only: one untimed line per paragraph, with no invented speaker.
	units, err = parseOpenRouterUnits(config.OpenRouterMetaModel, []byte(`{"text":"First line.\n\nSecond line.","usage":{"seconds":4}}`))
	if err != nil || len(units) != 2 || !units[0].Untimed || units[0].Speaker != smartSpeaker || units[1].Text != "Second line." {
		t.Fatalf("units = %+v, %v", units, err)
	}

	// A timed model that returns no timing is flagged, not passed off as timed.
	units, err = parseOpenRouterUnits(config.OpenRouterMicrosoftModel, []byte(`{"text":"Hello."}`))
	if err != nil || len(units) != 1 || units[0].Speaker != untranscribedSpeaker || !strings.HasPrefix(units[0].Text, "[word timestamps unavailable]") {
		t.Fatalf("units = %+v, %v", units, err)
	}

	if _, err := parseOpenRouterUnits(config.OpenRouterMetaModel, []byte(`{"text":"  "}`)); !errors.Is(err, ErrNoWordAnnotations) {
		t.Fatalf("empty transcript error = %v", err)
	}
}

func TestOpenRouterErrorsAreRedactedAndRetried(t *testing.T) {
	d, path := openRouterDeps(t, config.OpenRouterMetaModel)
	if err := ValidateSpeechCredentials(&config.TranscriptionDeps{ModelName: config.OpenRouterMetaModel}); err == nil {
		t.Fatal("accepted a missing OpenRouter key")
	}

	// A provider failure can arrive inside an HTTP 200 body.
	client := &http.Client{Transport: speechTransport(func(r *http.Request) (*http.Response, error) {
		r.Body.Close()
		return openRouterResponse(http.StatusOK, `{"error":{"code":502,"message":"upstream said or-secret"}}`), nil
	})}
	if _, err := transcribeSpeechUnits(context.Background(), d, path, client); err == nil || strings.Contains(err.Error(), "or-secret") || !strings.Contains(err.Error(), "502") {
		t.Fatalf("in-body error = %v", err)
	}

	client.Transport = speechTransport(func(r *http.Request) (*http.Response, error) {
		r.Body.Close()
		return openRouterResponse(http.StatusPaymentRequired, `{"error":{"code":402,"message":"or-secret"}}`), nil
	})
	if _, err := transcribeSpeechUnits(context.Background(), d, path, client); err == nil || strings.Contains(err.Error(), "or-secret") || !strings.Contains(err.Error(), "credits") {
		t.Fatalf("402 error = %v", err)
	}

	// The same failure is retried, so one bad chunk does not fail the run.
	bodyCalls := 0
	client.Transport = speechTransport(func(r *http.Request) (*http.Response, error) {
		r.Body.Close()
		if bodyCalls++; bodyCalls == 1 {
			return openRouterResponse(http.StatusOK, `{"error":{"code":502,"message":"busy"}}`), nil
		}
		return openRouterResponse(http.StatusOK, `{"text":"Recovered."}`), nil
	})
	if units, err := transcribeSpeechUnits(context.Background(), d, path, client); err != nil || bodyCalls != 2 || len(units) != 1 {
		t.Fatalf("in-body retry: units = %+v, calls = %d, err = %v", units, bodyCalls, err)
	}

	calls := 0
	client.Transport = speechTransport(func(r *http.Request) (*http.Response, error) {
		r.Body.Close()
		if calls++; calls == 1 {
			res := openRouterResponse(http.StatusServiceUnavailable, `{}`)
			res.Header.Set("Retry-After", "1")
			return res, nil
		}
		return openRouterResponse(http.StatusOK, `{"text":"Recovered."}`), nil
	})
	units, err := transcribeSpeechUnits(context.Background(), d, path, client)
	if err != nil || calls != 2 || len(units) != 1 || units[0].Text != "Recovered." {
		t.Fatalf("retry: units = %+v, calls = %d, err = %v", units, calls, err)
	}
}

func TestOpenRouterLanguage(t *testing.T) {
	for _, tc := range []struct{ model, code, want string }{
		{config.OpenRouterMicrosoftModel, "en-US", "en"},
		{config.OpenRouterMicrosoftModel, "cmn-Hans-CN", "zh"},
		// Forcing Mandarin on Cantonese or Traditional Chinese audio is wrong.
		{config.OpenRouterMicrosoftModel, "yue-HK", ""},
		{config.OpenRouterMicrosoftModel, "zh-TW", ""},
		{config.OpenRouterMicrosoftModel, "fil-PH", ""},
		{config.OpenRouterMicrosoftModel, "no-NO", "nb"},
		{config.OpenRouterMicrosoftModel, "xx-XX", ""}, // not a language MAI lists
		{config.OpenRouterGeminiModel, "pt-BR", "pt"},
		{config.OpenRouterGeminiModel, "cmn-Hans-CN", "zh"},
		{config.OpenRouterMetaModel, "yue-HK", ""},
		{config.OpenRouterMetaModel, "haw-US", ""},
	} {
		if got := openRouterLanguage(tc.model, tc.code); got != tc.want {
			t.Errorf("openRouterLanguage(%q, %q) = %q, want %q", tc.model, tc.code, got, tc.want)
		}
	}
}

// Text-only chunks keep their order and sit at the start of their chunk.
func TestOpenRouterTextChunksStitchBySection(t *testing.T) {
	var chunks [][]TimedUnit
	for i, body := range []string{`{"text":"First minute."}`, `{"text":"Second minute."}`} {
		units, err := parseOpenRouterUnits(config.OpenRouterMetaModel, []byte(body))
		if err != nil {
			t.Fatal(err)
		}
		for j := range units {
			units[j].StartMS += int64(i) * 60000
			units[j].EndMS += int64(i) * 60000
		}
		chunks = append(chunks, units)
	}
	segs, err := StitchChunkSegments(chunks, []ChunkSpan{
		{StartMS: 0, EndMS: 60000, KeepFromMS: 0, KeepUntilMS: 60000},
		{StartMS: 60000, EndMS: 120000, KeepFromMS: 60000},
	})
	if err != nil || len(segs) != 2 || segs[0].Timestamp != "[00:00:00]" || segs[1].Timestamp != "[00:01:00]" ||
		segs[1].Text != "Second minute." || segs[1].Speaker != smartSpeaker || segs[1].Start != nil {
		t.Fatalf("segments = %+v, %v", segs, err)
	}
}
