package workflow

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/cyanxxy/transcription-agent-go/internal/agents"
	"github.com/cyanxxy/transcription-agent-go/internal/audio"
	"github.com/cyanxxy/transcription-agent-go/internal/models"
)

// workLine is one transcript line the review agent can read and change. Its
// ID stays the same for the whole run so the agent can refer to it.
type workLine struct {
	id   string
	span int
	seg  models.TranscriptSegment
	// source is the candidate the line came from, or agentSourceID when the
	// agent wrote it.
	source string
	notes  []string
	// unverified marks wording the agent changed without having heard the
	// audio there and without a candidate that says the same.
	unverified bool
	flagged    bool
}

const agentSourceID = "review_agent"

// workSpan is one section of the recording: the transcripts made of it and
// the lines currently chosen for it.
type workSpan struct {
	id       string
	index    int
	unit     audio.Chunk
	attempts []models.TranscriptCandidate
	lines    []*workLine
	method   string
	notes    []string
	degraded bool
}

// speakerSeam is a point where the sections before and after were transcribed
// without shared context, so their placeholder speaker labels may not match.
type speakerSeam struct {
	afterSpan int
	seconds   float64
	verified  bool
}

type reviewFlag struct {
	reason  string
	lineIDs []string
}

type heardRange struct{ start, end float64 }

// workspace is the transcript the review agent works on. Every change is
// applied here immediately, so the run keeps what was done if the agent stops
// early. Segments are always copied and then modified, never rebuilt, so
// precise start and end times survive.
type workspace struct {
	mu       sync.Mutex
	spans    []*workSpan
	byID     map[string]*workLine
	nextLine int
	seams    []speakerSeam
	flags    []reviewFlag
	heard    []heardRange
	changes  []string
}

func newWorkspace(units []audio.Chunk) *workspace {
	ws := &workspace{byID: make(map[string]*workLine)}
	for index, unit := range units {
		ws.spans = append(ws.spans, &workSpan{id: spanIDFor(index), index: index, unit: unit, method: "primary"})
	}
	return ws
}

func spanIDFor(index int) string { return fmt.Sprintf("span_%04d", index) }

func (ws *workspace) spanByID(id string) *workSpan {
	for _, span := range ws.spans {
		if span.id == strings.TrimSpace(id) {
			return span
		}
	}
	return nil
}

func (ws *workspace) newLineLocked(span int, seg models.TranscriptSegment, source string) *workLine {
	ws.nextLine++
	line := &workLine{id: fmt.Sprintf("L%04d", ws.nextLine), span: span, seg: seg, source: source}
	ws.byID[line.id] = line
	return line
}

// lastLineBeforeLocked returns the nearest line in an earlier span.
func (ws *workspace) linesBeforeLocked(span int) []models.TranscriptSegment {
	for index := span - 1; index >= 0; index-- {
		if lines := ws.spans[index].lines; len(lines) > 0 {
			out := make([]models.TranscriptSegment, len(lines))
			for i, line := range lines {
				out[i] = line.seg
			}
			return out
		}
	}
	return nil
}

// setSpanLocked replaces a span's lines with segs from one candidate. Lines
// that only repeat the end of the previous span, which happens when two
// sections share overlapping audio, are dropped.
func (ws *workspace) setSpanLocked(span *workSpan, segs []models.TranscriptSegment, source string) {
	for _, line := range span.lines {
		delete(ws.byID, line.id)
	}
	span.lines = nil
	if previous := ws.linesBeforeLocked(span.index); len(previous) > 0 && len(segs) > 0 {
		segs = segs[agents.OverlapCount(previous, segs):]
		for len(segs) > 0 && agents.IsDuplicateLine(previous[len(previous)-1], segs[0]) {
			segs = segs[1:]
		}
	}
	for _, seg := range segs {
		span.lines = append(span.lines, ws.newLineLocked(span.index, seg, source))
	}
}

func (ws *workspace) allLinesLocked() []*workLine {
	out := make([]*workLine, 0, len(ws.byID))
	for _, span := range ws.spans {
		out = append(out, span.lines...)
	}
	return out
}

// segments returns the current transcript in order.
func (ws *workspace) segments() []models.TranscriptSegment {
	ws.mu.Lock()
	defer ws.mu.Unlock()
	lines := ws.allLinesLocked()
	out := make([]models.TranscriptSegment, len(lines))
	for i, line := range lines {
		out[i] = line.seg
	}
	return out
}

func renderLine(line *workLine) string {
	return fmt.Sprintf("%s %s %s: %s", line.id, line.seg.Timestamp, line.seg.Speaker, line.seg.Text)
}

func renderLines(lines []*workLine) string {
	out := make([]string, len(lines))
	for i, line := range lines {
		out[i] = renderLine(line)
	}
	return strings.Join(out, "\n")
}

// linesBetweenLocked returns the lines whose start lies in [start, end].
func (ws *workspace) linesBetweenLocked(start, end float64) []*workLine {
	out := make([]*workLine, 0)
	for _, line := range ws.allLinesLocked() {
		if at := line.seg.StartSeconds(); at >= start && at <= end {
			out = append(out, line)
		}
	}
	return out
}

func (ws *workspace) heardLocked(seconds float64) bool {
	for _, clip := range ws.heard {
		if seconds >= clip.start-1 && seconds <= clip.end+1 {
			return true
		}
	}
	return false
}

// supportedLocked reports whether every word of text appears in the
// transcripts made of the span, meaning a model that heard the audio wrote it.
func (ws *workspace) supportedLocked(span *workSpan, text string) bool {
	have := make(map[string]struct{})
	for _, attempt := range span.attempts {
		for _, seg := range attempt.Segments {
			for _, word := range agents.NormalizeWords(seg.Text) {
				have[word] = struct{}{}
			}
		}
	}
	for _, word := range agents.NormalizeWords(text) {
		if _, ok := have[word]; !ok && word != "inaudible" {
			return false
		}
	}
	return true
}

// markWordingLocked records a wording change and whether evidence backs it.
func (ws *workspace) markWordingLocked(line *workLine, reason string) {
	span := ws.spans[line.span]
	line.source = agentSourceID
	line.unverified = !ws.heardLocked(line.seg.StartSeconds()) && !ws.supportedLocked(span, line.seg.Text)
	note := "Changed by the review agent"
	if reason = strings.TrimSpace(reason); reason != "" {
		note += ": " + reason
	}
	line.notes = append(line.notes, note)
	if span.method == "primary" || span.method == "agent_adopted" {
		span.method = "agent_edited"
	}
}

func sameWords(a, b string) bool {
	return strings.Join(agents.NormalizeWords(a), " ") == strings.Join(agents.NormalizeWords(b), " ")
}

// speakerCounts returns each speaker label with its number of lines, most
// frequent first.
func speakerCounts(lines []*workLine) []map[string]any {
	counts := make(map[string]int)
	order := make([]string, 0)
	for _, line := range lines {
		if _, ok := counts[line.seg.Speaker]; !ok {
			order = append(order, line.seg.Speaker)
		}
		counts[line.seg.Speaker]++
	}
	sort.SliceStable(order, func(i, j int) bool { return counts[order[i]] > counts[order[j]] })
	out := make([]map[string]any, len(order))
	for i, name := range order {
		out[i] = map[string]any{"speaker": name, "lines": counts[name]}
	}
	return out
}
