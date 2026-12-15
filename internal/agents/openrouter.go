package agents

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"mime/multipart"
	"net/http"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
)

// OpenRouter's speech-to-text endpoint (checked 2026-12-15:
// https://openrouter.ai/docs/guides/overview/multimodal/stt). An upload is
// capped at 25 MB, and the upstream provider times out after 60 seconds of
// processing, so runs send short chunks of 16 kHz WAV.
const (
	openRouterEndpoint     = "https://openrouter.ai/api/v1/audio/transcriptions"
	openRouterUploadLimit  = 25_000_000
	openRouterSampleRate   = "16000"
	openRouterMaxKeyterms  = 1000
	openRouterKeytermRunes = 100
)

// writeOpenRouterFields writes the form fields of a transcription request.
// Only parameters the catalog lists for the model are sent; the rest are
// rejected with HTTP 400.
func writeOpenRouterFields(writer *multipart.Writer, d *config.TranscriptionDeps) error {
	model := config.OpenRouterModels[d.ModelName]
	fields := [][2]string{{"model", d.ModelName}}
	if model.Verbose {
		fields = append(fields, [2]string{"response_format", "verbose_json"})
	}
	if model.Timed {
		fields = append(fields,
			[2]string{"timestamp_granularities[]", "word"},
			[2]string{"timestamp_granularities[]", "segment"},
			[2]string{"diarize", "true"},
		)
	}
	// One forced language; otherwise the provider detects it.
	if len(d.LanguageCodes) == 1 {
		if language := openRouterLanguage(d.ModelName, d.LanguageCodes[0]); language != "" {
			fields = append(fields, [2]string{"language", language})
		}
	}
	// A term is repeated as its own part: a JSON array in one part would be
	// read as a single literal term.
	terms := 0
	for _, term := range d.CustomVocabulary {
		term = strings.TrimSpace(term)
		if term == "" || utf8.RuneCountInString(term) > openRouterKeytermRunes {
			continue
		}
		if terms++; terms > openRouterMaxKeyterms {
			break
		}
		fields = append(fields, [2]string{"keyterms[]", term})
	}
	for _, field := range fields {
		if err := writer.WriteField(field[0], field[1]); err != nil {
			return err
		}
	}
	return nil
}

// openRouterLanguage maps a BCP-47 code to the ISO-639-1 code OpenRouter
// takes, or "" to leave detection automatic. Forcing a language is a strong
// hint, so one without a two-letter code (Cantonese, Filipino) or one
// MAI-Transcribe does not list is not sent.
func openRouterLanguage(model, code string) string {
	language := strings.ToLower(strings.Split(code, "-")[0])
	if model == config.OpenRouterMicrosoftModel {
		language = microsoftLanguage(code)
	} else if language == "cmn" {
		language = "zh"
	}
	if len(language) != 2 {
		return ""
	}
	return language
}

// parseOpenRouterUnits reads a transcription response. Words are used when
// the provider timed them, then timed segments as turns; text without timing
// becomes Untimed units, one per line, at the start of the request's audio.
func parseOpenRouterUnits(model string, data []byte) ([]TimedUnit, error) {
	var response struct {
		// A provider failure after the response began arrives with HTTP 200.
		Error *struct {
			Code json.RawMessage `json:"code"`
		} `json:"error"`
		Text     string `json:"text"`
		Segments []struct {
			Start   *float64        `json:"start"`
			End     *float64        `json:"end"`
			Text    string          `json:"text"`
			Speaker json.RawMessage `json:"speaker"`
		} `json:"segments"`
		Words []struct {
			Word    string          `json:"word"`
			Type    string          `json:"type"`
			Start   *float64        `json:"start"`
			End     *float64        `json:"end"`
			Speaker json.RawMessage `json:"speaker"`
		} `json:"words"`
	}
	if err := json.Unmarshal(data, &response); err != nil {
		return nil, fmt.Errorf("decode OpenRouter transcript: %w", err)
	}
	if response.Error != nil {
		// The message can echo the request, so only the code is reported.
		code := strings.Trim(string(response.Error.Code), `"`)
		if code == "" || code == "null" {
			code = "unknown"
		}
		return nil, fmt.Errorf("%s: OpenRouter reported provider error %s: %w", model, code, errOpenRouterProvider)
	}
	milliseconds := func(seconds *float64) (int64, bool) {
		if seconds == nil || *seconds < 0 || math.IsNaN(*seconds) || math.IsInf(*seconds, 0) {
			return 0, false
		}
		return int64(math.Round(*seconds * 1000)), true
	}
	speaker := func(raw json.RawMessage) string {
		if label := strings.Trim(string(bytes.TrimSpace(raw)), `"`); label != "null" {
			return label
		}
		return ""
	}
	var words []TimedUnit
	for _, word := range response.Words {
		text := strings.TrimSpace(word.Word)
		start, ok := milliseconds(word.Start)
		if text == "" || !ok || word.Type == "audio_event" {
			continue
		}
		end, _ := milliseconds(word.End)
		words = append(words, TimedUnit{Text: text, Speaker: speaker(word.Speaker), StartMS: start, EndMS: max(start, end)})
	}
	sort.SliceStable(words, func(i, j int) bool { return words[i].StartMS < words[j].StartMS })
	var turns []TimedUnit
	for _, segment := range response.Segments {
		text := strings.TrimSpace(segment.Text)
		start, ok := milliseconds(segment.Start)
		if text == "" {
			continue
		}
		if !ok {
			turns = nil
			break
		}
		end, _ := milliseconds(segment.End)
		turns = append(turns, TimedUnit{Text: text, Speaker: speaker(segment.Speaker), StartMS: start, EndMS: max(start, end), Turn: true})
	}
	sort.SliceStable(turns, func(i, j int) bool { return turns[i].StartMS < turns[j].StartMS })
	units := words
	if len(turns) > 0 {
		// Words can lack the case and punctuation of the segment's text, so
		// each word only times its place in that text. A segment whose words
		// do not spell its text keeps those words as they are, and one
		// without words stays a whole turn.
		units = nil
		next := 0
		for i, turn := range turns {
			from := next
			for next < len(words) && (i == len(turns)-1 || words[next].StartMS < turns[i+1].StartMS) {
				next++
			}
			own := words[from:next]
			timings := make([]microsoftWord, len(own))
			for j, word := range own {
				start, duration := float64(word.StartMS), float64(word.EndMS-word.StartMS)
				timings[j] = microsoftWord{Text: word.Text, Start: &start, Duration: &duration}
			}
			label := turn.Speaker
			if label == "" && len(own) > 0 {
				label = own[0].Speaker
			}
			switch aligned := timedPhraseWords(turn.Text, label, timings); {
			case aligned != nil:
				units = append(units, aligned...)
			case len(own) > 0:
				units = append(units, own...)
			default:
				units = append(units, turn)
			}
		}
	}
	if len(units) > 0 {
		sort.SliceStable(units, func(i, j int) bool { return units[i].StartMS < units[j].StartMS })
		return units, nil
	}
	// Text only, like smart mode: lines without a speaker.
	label, prefix := smartSpeaker, ""
	if config.OpenRouterModels[model].Timed {
		// The timing that was asked for is missing: flag the text.
		label, prefix = untranscribedSpeaker, "[word timestamps unavailable] "
	}
	for line := range strings.SplitSeq(response.Text, "\n") {
		if line = strings.TrimSpace(line); line != "" {
			units = append(units, TimedUnit{Text: prefix + line, Speaker: label, Turn: true, Untimed: true})
		}
	}
	if len(units) == 0 {
		// Wrap the shared sentinel so a silent or music-only chunk becomes a
		// gap marker instead of failing the whole chunked run.
		return nil, fmt.Errorf("%s returned no transcript text: %w", model, ErrNoWordAnnotations)
	}
	return units, nil
}

// openRouterHint explains a failed request without quoting the response.
func openRouterHint(status int) string {
	switch status {
	case http.StatusUnauthorized:
		return "check the OpenRouter API key"
	case http.StatusPaymentRequired:
		return "the OpenRouter account is out of credits or over its spending limit"
	case http.StatusForbidden:
		return "the OpenRouter key may not use this model; check its limits and your account's provider settings"
	case http.StatusNotFound:
		return "the model is not available to this OpenRouter account"
	case http.StatusRequestEntityTooLarge:
		return "reduce chunk duration"
	case http.StatusTooManyRequests:
		return "OpenRouter rate limit; retry later"
	case http.StatusBadRequest:
		return "OpenRouter rejected the request; the model may no longer accept these options"
	}
	if status >= http.StatusInternalServerError {
		return "the provider behind OpenRouter failed or timed out; retry later or use shorter chunks"
	}
	return "provider rejected transcription"
}

var errOpenRouterKey = errors.New("OpenRouter models require OPENROUTER_API_KEY")

// errOpenRouterProvider marks a provider failure reported inside an HTTP 200
// response. It is retried like a 5xx.
var errOpenRouterProvider = errors.New("the provider behind OpenRouter failed")
