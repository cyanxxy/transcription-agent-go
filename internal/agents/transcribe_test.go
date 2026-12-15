package agents

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
)

func TestTranscribeSortsAnnotationsAcrossBlocks(t *testing.T) {
	var resp gemini.Interaction
	if err := json.Unmarshal([]byte(transcribeFixture), &resp); err != nil {
		t.Fatal(err)
	}
	want, err := parseTranscribeSegments(&resp)
	if err != nil {
		t.Fatal(err)
	}
	words := resp.Steps[0].Content[0].Annotations
	resp.Steps[0].Content = []gemini.InteractionContent{
		{Type: "text", Annotations: []gemini.WordInfo{words[2], words[1]}},
		{Type: "text", Annotations: []gemini.WordInfo{words[0]}},
	}
	got, err := parseTranscribeSegments(&resp)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("parseTranscribeSegments() = %#v, want %#v", got, want)
	}
	if resp.Steps[0].Content[0].Annotations[0].Text != "Hi!" {
		t.Fatal("parser mutated the provider response")
	}
}

func TestTranscribeAllowsOverlapsAndPreservesEqualStartOrder(t *testing.T) {
	resp := &gemini.Interaction{Steps: []gemini.InteractionStep{{Type: "model_output", Content: []gemini.InteractionContent{{Type: "text", Annotations: []gemini.WordInfo{
		{Type: "word_info", Text: "Later.", Speaker: "a", StartOffset: "10s", EndOffset: "11s"},
		{Type: "word_info", Text: "First", Speaker: "a", StartOffset: "2s", EndOffset: "4s"},
		{Type: "word_info", Text: "second.", Speaker: "a", StartOffset: "2s", EndOffset: "3s"},
		{Type: "word_info", Text: "Yes.", Speaker: "b", StartOffset: "2.5s", EndOffset: "3.5s"},
	}}}}}}
	got, err := parseTranscribeSegments(resp)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[0].Text != "First second." || got[1].Text != "Yes." || got[2].Text != "Later." {
		t.Fatalf("unexpected segments: %#v", got)
	}
	if got[0].Timestamp != "[00:00:02]" || got[2].Timestamp != "[00:00:10]" || got[1].Speaker != "Speaker 2" {
		t.Fatalf("unexpected timing or speakers: %#v", got)
	}
}

const transcribeFixture = `{"id":"speech","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"Hello world. Hi!","annotations":[{"type":"word_info","text":"Hello","speaker":"spk_1","start_offset":"0.100s","end_offset":"0.450s"},{"type":"word_info","text":"world.","speaker":"spk_1","start_offset":"0.500s","end_offset":"0.850s"},{"type":"word_info","text":"Hi!","speaker":"spk_2","start_offset":"2.100s","end_offset":"2.450s"}]}]}]}`

func TestTranscribeRequestAndChunkOffsets(t *testing.T) {
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		if r.URL.Path != "/v1beta/interactions" {
			t.Errorf("path = %s", r.URL.Path)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if body["model"] != "gemini-transcribe-1" || body["store"] != false {
			t.Errorf("request = %#v", body)
		}
		for _, key := range []string{"system_instruction", "response_format", "tools", "service_tier"} {
			if _, ok := body[key]; ok {
				t.Errorf("unsupported field %s", key)
			}
		}
		input := body["input"].([]any)
		if len(input) != 1 {
			t.Errorf("input = %#v", input)
			return
		}
		audio := input[0].(map[string]any)
		if audio["type"] != "audio" || audio["mime_type"] != "audio/m4a" || audio["uri"] != "https://files.example/audio" {
			t.Errorf("audio = %#v", audio)
		}
		generation := body["generation_config"].(map[string]any)
		if len(generation) != 1 {
			t.Errorf("unexpected generation controls: %#v", generation)
		}
		mode := generation["transcription_config"].(map[string]any)["mode"].(map[string]any)
		if mode["type"] != "verbatim" || mode["diarization_mode"] != "speaker" {
			t.Errorf("mode = %#v", mode)
		}
		granularities := mode["timestamp_granularities"].([]any)
		if len(granularities) != 1 || granularities[0] != "word" {
			t.Errorf("granularities = %#v", granularities)
		}
		_, _ = w.Write([]byte(transcribeFixture))
	}))
	defer srv.Close()
	deps, err := config.NewTranscriptionDeps("test", config.WithServiceTier("flex"))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	agent := NewTranscriptionAgent(deps, gemini.NewClient("test").WithEndpoint(srv.URL))
	segments, err := agent.Run(context.Background(), TranscribeInput{
		AudioPath: "audio.m4a", CustomPrompt: "custom prompt", PreviousContext: "previous",
		UploadedFile: &gemini.FileInfo{URI: "https://files.example/audio", MIMEType: "video/mp4"},
		ChunkInfo:    &ChunkInfo{StartMS: 65000, DurationMS: 10000}, AudioDurationSeconds: 10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if requests != 1 || len(segments) != 2 {
		t.Fatalf("requests=%d segments=%#v", requests, segments)
	}
	if segments[0].Timestamp != "[00:01:05]" || segments[0].Speaker != "Speaker 1" || segments[0].Text != "Hello world." {
		t.Errorf("first = %#v", segments[0])
	}
	if segments[1].Timestamp != "[00:01:07]" || segments[1].Speaker != "Speaker 2" {
		t.Errorf("second = %#v", segments[1])
	}
	_, err = agent.Run(context.Background(), TranscribeInput{AudioPath: "audio.wav", AudioDurationSeconds: 901})
	if err == nil || requests != 1 {
		t.Fatalf("oversized audio should fail before upload: %v", err)
	}
}

func TestTranscribeRejectsMissingAnnotations(t *testing.T) {
	for _, change := range []string{"missing", "untimed"} {
		t.Run(change, func(t *testing.T) {
			var resp gemini.Interaction
			if err := json.Unmarshal([]byte(transcribeFixture), &resp); err != nil {
				t.Fatal(err)
			}
			words := resp.Steps[0].Content[0].Annotations
			switch change {
			case "missing":
				resp.Steps[0].Content[0].Annotations = nil
			case "untimed":
				for i := range words {
					words[i].StartOffset, words[i].EndOffset = "", ""
				}
			}
			if _, err := parseTranscribeSegments(&resp); !errors.Is(err, ErrNoWordAnnotations) {
				t.Fatalf("err = %v, want ErrNoWordAnnotations", err)
			}
		})
	}
}

// One inconsistent word offset must not discard the rest of the response.
func TestTranscribeRepairsInconsistentWordOffsets(t *testing.T) {
	for _, tc := range []struct {
		name, start, end string
		wantFrom, wantTo int64
	}{
		{"bad_start", "invalid", "0.850s", 450, 850},
		{"negative_start", "-1s", "0.850s", 450, 850},
		{"missing_start", "", "0.850s", 450, 850},
		{"missing_end", "0.500s", "", 500, 500},
		{"reversed", "0.500s", "0.300s", 500, 500},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var resp gemini.Interaction
			if err := json.Unmarshal([]byte(transcribeFixture), &resp); err != nil {
				t.Fatal(err)
			}
			words := resp.Steps[0].Content[0].Annotations
			words[1].StartOffset, words[1].EndOffset = tc.start, tc.end
			units, repaired, err := transcribeWordUnits(&resp, 0)
			if err != nil {
				t.Fatal(err)
			}
			if repaired != 1 || len(units) != 3 {
				t.Fatalf("repaired=%d units=%#v", repaired, units)
			}
			if got := units[1]; got.Text != "world." || got.StartMS != tc.wantFrom || got.EndMS != tc.wantTo {
				t.Fatalf("units[1] = %#v, want %d-%d", got, tc.wantFrom, tc.wantTo)
			}
			if segs, err := parseTranscribeSegments(&resp); err != nil || len(segs) != 2 {
				t.Fatalf("segments=%#v err=%v", segs, err)
			}
		})
	}
}

func TestTranscribeGroupsSpeakerTurnsAndPauses(t *testing.T) {
	var resp gemini.Interaction
	if err := json.Unmarshal([]byte(transcribeFixture), &resp); err != nil {
		t.Fatal(err)
	}
	words := resp.Steps[0].Content[0].Annotations
	words[1].Text = "world"
	words[2].Text = "again"
	words[2].Speaker = "spk_1"
	words[2].StartOffset, words[2].EndOffset = "5s", "6s"
	segments, err := parseTranscribeSegments(&resp)
	if err != nil || len(segments) != 2 {
		t.Fatalf("segments=%#v error=%v", segments, err)
	}
	if segments[0].Text != "Hello world" || segments[1].Timestamp != "[00:00:05]" || segments[1].Speaker != "Speaker 1" {
		t.Fatalf("segments=%#v", segments)
	}
	words[2].StartOffset, words[2].EndOffset = "1s", "2s"
	words[2].Speaker = "spk_2"
	segments, err = parseTranscribeSegments(&resp)
	if err != nil || len(segments) != 2 || segments[1].Speaker != "Speaker 2" {
		t.Fatalf("speaker switch: %#v %v", segments, err)
	}
}

func TestTranscribeWordByteOffsets(t *testing.T) {
	start, end := 0, len("你好")
	resp := &gemini.Interaction{Steps: []gemini.InteractionStep{{Type: "model_output", Content: []gemini.InteractionContent{{Type: "text", Text: "你好 world", Annotations: []gemini.WordInfo{{Type: "word_info", StartIndex: &start, EndIndex: &end, StartOffset: "1s", EndOffset: "2s"}}}}}}}
	segs, err := parseTranscribeSegments(resp)
	if err != nil || len(segs) != 1 || segs[0].Text != "你好" {
		t.Fatalf("%v %v", segs, err)
	}
	end = 1
	if _, err := parseTranscribeSegments(resp); err == nil {
		t.Fatal("accepted split UTF-8")
	}
	end = 100
	if _, err := parseTranscribeSegments(resp); err == nil {
		t.Fatal("accepted invalid range")
	}
}

func TestTranscribeWithoutWordAnnotations(t *testing.T) {
	for _, tc := range []struct {
		name, response, wantText string
		wantError                bool
	}{
		{"text without annotations", `{"id":"speech","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"Hello world"}]}]}`, "[word timestamps unavailable] Hello world", false},
		{"empty completed response", `{"id":"speech","status":"completed","steps":[]}`, "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(tc.response))
			}))
			defer srv.Close()
			deps, err := config.NewTranscriptionDeps("test")
			if err != nil {
				t.Fatal(err)
			}
			defer deps.Cleanup()
			agent := NewTranscriptionAgent(deps, gemini.NewClient("test").WithEndpoint(srv.URL))
			segments, err := agent.Run(context.Background(), TranscribeInput{
				AudioPath:    "audio.m4a",
				UploadedFile: &gemini.FileInfo{URI: "https://files.example/audio", MIMEType: "audio/m4a"},
				ChunkInfo:    &ChunkInfo{StartMS: 30000, DurationMS: 10000},
			})
			if tc.wantError {
				if !errors.Is(err, ErrNoWordAnnotations) {
					t.Fatalf("error = %v, want ErrNoWordAnnotations", err)
				}
				return
			}
			if err != nil || len(segments) != 1 || segments[0].Timestamp != "[00:00:30]" ||
				segments[0].Speaker != "Untranscribed" || segments[0].Text != tc.wantText {
				t.Fatalf("segments = %#v, error = %v", segments, err)
			}
		})
	}
}

func TestSmartModeRequestAndUntimedSegments(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		transcription := body["generation_config"].(map[string]any)["transcription_config"].(map[string]any)
		mode := transcription["mode"].(map[string]any)
		// Smart mode rejects timestamps and diarization.
		if len(mode) != 1 || mode["type"] != "smart" {
			t.Errorf("mode = %#v", mode)
		}
		vocabulary, _ := transcription["custom_vocabulary"].([]any)
		if len(vocabulary) != 1 || vocabulary[0] != "Kubernetes" {
			t.Errorf("custom_vocabulary = %#v", transcription["custom_vocabulary"])
		}
		_, _ = w.Write([]byte(`{"id":"smart","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"For the meeting, invite Bob and Carol.\n\n1. Review budget\n2. Finalize timeline\n"}]}]}`))
	}))
	defer srv.Close()
	deps, err := config.NewTranscriptionDeps("test", config.WithTranscriptionMode("smart"))
	if err != nil {
		t.Fatal(err)
	}
	defer deps.Cleanup()
	deps.CustomVocabulary = []string{"Kubernetes"}
	agent := NewTranscriptionAgent(deps, gemini.NewClient("test").WithEndpoint(srv.URL))
	// Smart mode has no diarization, so the 15-minute limit does not apply.
	segments, err := agent.Run(context.Background(), TranscribeInput{
		AudioPath: "audio.m4a", UploadedFile: &gemini.FileInfo{URI: "https://files.example/audio", MIMEType: "audio/m4a"},
		ChunkInfo: &ChunkInfo{StartMS: 1500000, DurationMS: 1500000}, AudioDurationSeconds: 1500,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(segments) != 3 || segments[0].Text != "For the meeting, invite Bob and Carol." || segments[2].Text != "2. Finalize timeline" {
		t.Fatalf("segments = %#v", segments)
	}
	for _, segment := range segments {
		if segment.Timestamp != "[00:25:00]" || segment.Speaker != "Transcript" || segment.Start != nil || segment.End != nil {
			t.Errorf("segment = %#v", segment)
		}
	}
	if _, err := smartTextUnits(" \n", 0); !errors.Is(err, ErrNoTranscriptText) {
		t.Errorf("empty smart text error = %v", err)
	}
}
