package workflow

import (
	"strings"

	"github.com/cyanxxy/transcription-agent-go/internal/agents"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

// diffHunk is one place where a second transcript words things differently.
type diffHunk struct {
	lineID    string
	timestamp string
	current   string
	candidate string
}

type diffWord struct {
	shown string // the word as written
	key   string // the word without case or punctuation
	line  int    // index of the line it came from
}

const (
	maxDiffCells   = 16_000_000
	diffContext    = 3
	maxDiffHunks   = 40
	maxWordsInSide = 60
)

func diffWords(texts []string) []diffWord {
	out := make([]diffWord, 0)
	for line, text := range texts {
		for _, shown := range strings.Fields(text) {
			key := strings.Join(agents.NormalizeWords(shown), "")
			if key == "" {
				continue
			}
			out = append(out, diffWord{shown: shown, key: key, line: line})
		}
	}
	return out
}

// diffTranscripts compares the current lines of a span with another
// transcript of the same audio, word by word and ignoring case and
// punctuation. It returns how similar they are (0 to 1) and where they differ.
// more counts differences left out to keep the result short.
func diffTranscripts(lines []*workLine, candidate []models.TranscriptSegment) (similarity float64, hunks []diffHunk, more int) {
	currentTexts := make([]string, len(lines))
	for i, line := range lines {
		currentTexts[i] = line.seg.Text
	}
	candidateTexts := make([]string, len(candidate))
	for i, seg := range candidate {
		candidateTexts[i] = seg.Text
	}
	a, b := diffWords(currentTexts), diffWords(candidateTexts)
	if len(a) == 0 && len(b) == 0 {
		return 1, nil, 0
	}
	if len(a) == 0 || len(b) == 0 {
		return 0, nil, 0
	}
	if len(a)*len(b) > maxDiffCells {
		return wordSimilarity(strings.Join(currentTexts, " "), strings.Join(candidateTexts, " ")), nil, 0
	}

	// Longest common subsequence, filled from the end so the walk below can
	// read it forwards.
	width := len(b) + 1
	table := make([]uint16, (len(a)+1)*width)
	for i := len(a) - 1; i >= 0; i-- {
		for j := len(b) - 1; j >= 0; j-- {
			switch {
			case a[i].key == b[j].key:
				table[i*width+j] = table[(i+1)*width+j+1] + 1
			case table[(i+1)*width+j] >= table[i*width+j+1]:
				table[i*width+j] = table[(i+1)*width+j]
			default:
				table[i*width+j] = table[i*width+j+1]
			}
		}
	}
	similarity = 2 * float64(table[0]) / float64(len(a)+len(b))

	type gap struct{ aFrom, aTo, bFrom, bTo int }
	gaps := make([]gap, 0)
	i, j := 0, 0
	open := false
	start := gap{}
	closeGap := func() {
		if open {
			start.aTo, start.bTo = i, j
			gaps = append(gaps, start)
			open = false
		}
	}
	for i < len(a) || j < len(b) {
		if i < len(a) && j < len(b) && a[i].key == b[j].key {
			closeGap()
			i++
			j++
			continue
		}
		if !open {
			open = true
			start = gap{aFrom: i, bFrom: j}
		}
		if j >= len(b) || (i < len(a) && table[(i+1)*width+j] >= table[i*width+j+1]) {
			i++
		} else {
			j++
		}
	}
	closeGap()

	side := func(words []diffWord, from, to int) string {
		lo, hi := max(0, from-diffContext), min(len(words), to+diffContext)
		shown := make([]string, 0, hi-lo)
		for index := lo; index < hi; index++ {
			shown = append(shown, words[index].shown)
		}
		if len(shown) > maxWordsInSide {
			shown = append(shown[:maxWordsInSide], "…")
		}
		return strings.Join(shown, " ")
	}
	for _, g := range gaps {
		if len(hunks) >= maxDiffHunks {
			more++
			continue
		}
		anchor := min(g.aFrom, len(a)-1)
		line := lines[a[anchor].line]
		hunks = append(hunks, diffHunk{
			lineID: line.id, timestamp: line.seg.Timestamp,
			current: side(a, g.aFrom, g.aTo), candidate: side(b, g.bFrom, g.bTo),
		})
	}
	return similarity, hunks, more
}
