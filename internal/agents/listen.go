package agents

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"strings"

	"github.com/cyanxxy/transcription-agent-go/internal/config"
	"github.com/cyanxxy/transcription-agent-go/internal/gemini"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
	"github.com/cyanxxy/transcription-agent-go/internal/obs"
)

const listenSystemInstruction = `You answer questions about a short audio clip from a longer recording.

RULES:
- Answer only from what you can hear in this clip.
- Quote spoken words exactly as said, in the language they are spoken in.
- If something cannot be heard clearly, say so plainly instead of guessing.
- Be brief: the answer is read by another model that is correcting a transcript.`

// ListenInput is one question about part of the recording. The audio is
// either Recording, an upload of the whole file from which the API takes the
// range itself, or ClipPath, a file already cut to the range.
type ListenInput struct {
	Recording *gemini.FileInfo
	// RecordingPath is the local path behind Recording, used for its type.
	RecordingPath string
	ClipPath      string
	StartSeconds  float64 // position of the range in the full recording
	EndSeconds    float64
	Question      string
	// Transcript is the current text for this range, so the answer can say
	// which of its lines are right or wrong.
	Transcript string
}

// Listener sends a clip of the recording to a Gemini model with a question.
// The review agent uses it to settle what was actually said.
type Listener struct {
	Deps   *config.TranscriptionDeps
	Client *gemini.Client
}

// NewListener builds a Listener that asks the run's review model.
func NewListener(deps *config.TranscriptionDeps, client *gemini.Client) *Listener {
	return &Listener{Deps: deps, Client: client}
}

// Run asks the question about the range and returns the model's answer.
func (l *Listener) Run(ctx context.Context, in ListenInput) (string, error) {
	if strings.TrimSpace(in.Question) == "" {
		return "", errors.New("question is required")
	}
	logger := obs.LoggerFrom(ctx).With("component", "listen", "model", l.Deps.JudgeModelName)
	var audio gemini.InteractionContent
	switch {
	case in.Recording != nil:
		audio = gemini.InteractionContent{
			Type: "audio", URI: in.Recording.URI, MIMEType: interactionAudioMIME(in.RecordingPath, in.Recording.MIMEType),
			Processing: gemini.AudioRange(in.StartSeconds, in.EndSeconds),
		}
	case strings.TrimSpace(in.ClipPath) != "":
		file, err := l.Client.UploadFile(ctx, in.ClipPath)
		if err != nil {
			return "", fmt.Errorf("upload clip: %w", err)
		}
		defer func() {
			cleanupCtx, cancel := obs.DetachWithTimeout(ctx, defaultCleanupTimeout)
			defer cancel()
			if delErr := l.Client.DeleteFile(cleanupCtx, file.Name); delErr != nil {
				logger.Warn("failed to delete uploaded clip", slog.String("file", file.Name), slog.String("error", delErr.Error()))
			}
		}()
		audio = gemini.InteractionContent{Type: "audio", URI: file.URI, MIMEType: interactionAudioMIME(in.ClipPath, file.MIMEType)}
	default:
		return "", errors.New("a recording or a clip is required")
	}

	parts := []string{fmt.Sprintf(
		"This clip covers %s to %s of the recording.",
		models.FormatTimestamp(in.StartSeconds), models.FormatTimestamp(in.EndSeconds),
	)}
	if transcript := strings.TrimSpace(in.Transcript); transcript != "" {
		parts = append(parts, "Current transcript for this range (it may contain mistakes):\n"+transcript)
	}
	parts = append(parts, "Question: "+strings.TrimSpace(in.Question))

	store := false
	model := l.Deps.JudgeModelName
	req := &gemini.InteractionRequest{
		Model: model,
		Input: []gemini.InteractionContent{
			{Type: "text", Text: strings.Join(parts, "\n\n")},
			audio,
		},
		Store:             &store,
		SystemInstruction: listenSystemInstruction,
		ServiceTier:       l.Deps.ServiceTier,
		GenerationConfig: &gemini.InteractionGenerationConfig{
			// Thinking counts toward this cap; a low one can leave no answer.
			MaxOutputTokens: l.Deps.MaxOutputTokens,
			ThinkingLevel:   config.ThinkingLevelFor(model, "low"),
		},
		EstimatedInputTokens: int(math.Ceil(max(0, in.EndSeconds-in.StartSeconds) * 32)),
	}
	resp, err := l.Client.CreateInteraction(ctx, req)
	if err != nil {
		return "", fmt.Errorf("listen interaction: %w", err)
	}
	if err := resp.ValidateStatus(); err != nil {
		return "", fmt.Errorf("listen interaction: %w", err)
	}
	answer := strings.TrimSpace(resp.Text())
	if answer == "" {
		return "", errors.New("the model returned no answer for this clip")
	}
	return answer, nil
}
