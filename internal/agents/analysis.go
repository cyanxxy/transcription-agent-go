package agents

import (
	"fmt"
	"math"
	"strings"

	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

// EstimateTranscriptDuration guesses how much audio a transcript covers from
// its timestamps: the last timestamp plus one typical gap between lines.
func EstimateTranscriptDuration(segs []models.TranscriptSegment) float64 {
	if len(segs) == 0 {
		return 0
	}
	times := make([]float64, 0, len(segs))
	for _, seg := range segs {
		ts, err := models.ParseTimestampSeconds(seg.Timestamp)
		if err == nil {
			times = append(times, ts)
		}
	}
	if len(times) == 0 {
		return 0
	}
	last := times[len(times)-1]
	if len(times) == 1 {
		return math.Max(last+30, 30)
	}
	gapSum := 0.0
	gapCount := 0
	for i := 1; i < len(times); i++ {
		if times[i] > times[i-1] {
			gapSum += times[i] - times[i-1]
			gapCount++
		}
	}
	if gapCount == 0 {
		return math.Max(last+30, 30)
	}
	return math.Max(last+gapSum/float64(gapCount), 1)
}

// BoundaryReport summarizes seam problems in a run of transcript lines.
type BoundaryReport struct {
	DuplicateAdjacent  int
	NonMonotonic       int
	LargeTimestampGaps int
	SpeakerChanges     int
	Issues             []string
}

// AnalyzeBoundaries finds adjacent duplicate lines, timestamps that go
// backwards, gaps over 30 seconds, and speaker-label churn. It inspects text
// and timestamps only.
func AnalyzeBoundaries(segs []models.TranscriptSegment) BoundaryReport {
	report := BoundaryReport{Issues: []string{}}
	var prevTS float64
	for i, seg := range segs {
		ts, err := models.ParseTimestampSeconds(seg.Timestamp)
		if err != nil {
			report.Issues = append(report.Issues, fmt.Sprintf("Invalid timestamp at line %d", i))
			continue
		}
		if i > 0 {
			prev := segs[i-1]
			if duplicateBoundaryText(prev, seg) {
				report.DuplicateAdjacent++
			}
			if ts < prevTS {
				report.NonMonotonic++
			}
			if ts-prevTS > 30 {
				report.LargeTimestampGaps++
			}
			if normalizeSpeaker(prev.Speaker) != normalizeSpeaker(seg.Speaker) {
				report.SpeakerChanges++
			}
		}
		prevTS = ts
	}
	if report.DuplicateAdjacent > 0 {
		report.Issues = append(report.Issues, fmt.Sprintf("%d adjacent duplicate line(s)", report.DuplicateAdjacent))
	}
	if report.NonMonotonic > 0 {
		report.Issues = append(report.Issues, fmt.Sprintf("%d timestamp(s) going backwards", report.NonMonotonic))
	}
	if report.LargeTimestampGaps > 0 {
		report.Issues = append(report.Issues, fmt.Sprintf("%d timestamp gap(s) over 30 seconds", report.LargeTimestampGaps))
	}
	return report
}

// OverlapCount returns how many leading lines of next repeat the tail of prev,
// which happens when two chunks share overlapping audio.
func OverlapCount(prev, next []models.TranscriptSegment) int {
	return detectOverlapBoundary(prev, next)
}

// NormalizeWords lowercases text, strips punctuation, and splits it into words
// so transcripts can be compared without formatting noise.
func NormalizeWords(text string) []string {
	return strings.Fields(normalizeText(text))
}

// IsGenericSpeaker reports whether a label is a placeholder such as "Speaker 2".
func IsGenericSpeaker(label string) bool {
	return isGenericSpeaker(label)
}

// IsDuplicateLine reports whether b repeats a: the same words from the same
// speaker, or from a placeholder speaker label.
func IsDuplicateLine(a, b models.TranscriptSegment) bool {
	return duplicateBoundaryText(a, b)
}
