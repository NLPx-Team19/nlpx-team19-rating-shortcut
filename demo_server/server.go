package main

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"mime"
	"net"
	"net/http"
	"net/netip"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

//go:embed ui
var uiFiles embed.FS

const (
	maxChars = 5000 // the models read at most 512 word pieces anyway
	maxBody  = 6*maxChars + 64
	maxWait  = 25 * time.Second
	burst    = 150 // new texts per visitor at once, then perSec; a whole class can share one address
	perSec   = 5.0
)

type server struct {
	engine *engine
	files  map[string]file
	hosts  map[string]bool
	trust  netip.Addr // zero: nobody
	limit  limiter
}

type file struct {
	kind string
	body []byte
}

func newServer(e *engine, hosts []string, trust string) (*server, error) {
	s := &server{engine: e, files: map[string]file{}, hosts: map[string]bool{}, limit: limiter{seen: map[netip.Prefix]*bucket{}}}
	for _, h := range hosts {
		s.hosts[h] = true
	}
	if trust != "" {
		s.trust = netip.MustParseAddr(trust).Unmap()
	}
	for path, f := range map[string]struct{ name, kind string }{
		"/":                {"index.html", "text/html; charset=utf-8"},
		"/app.js":          {"app.js", "text/javascript; charset=utf-8"},
		"/style.css":       {"style.css", "text/css; charset=utf-8"},
		"/examples.json":   {"examples.json", "application/json"},
		"/bricolage.woff2": {"bricolage.woff2", "font/woff2"},
	} {
		body, err := fs.ReadFile(uiFiles, "ui/"+f.name)
		if err != nil {
			return nil, err
		}
		s.files[path] = file{f.kind, body}
	}
	return s, nil
}

// exampleTexts lists every text the examples can show, without rating first.
func (s *server) exampleTexts() []string {
	var doc struct{ Examples []struct{ Text string } }
	_ = json.Unmarshal(s.files["/examples.json"].body, &doc)
	var out []string
	for _, e := range doc.Examples {
		out = append(out, e.Text)
	}
	for _, e := range doc.Examples {
		for i := 1; i <= 10; i++ {
			out = append(out, e.Text+" "+strconv.Itoa(i)+"/10")
		}
	}
	return out
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h := w.Header()
	h.Set("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src data:; font-src 'self'; "+
		"base-uri 'none'; form-action 'none'; frame-ancestors 'none'; require-trusted-types-for 'script'; trusted-types 'none'")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Referrer-Policy", "no-referrer")
	h.Set("Cross-Origin-Opener-Policy", "same-origin")
	h.Set("Cross-Origin-Resource-Policy", "same-origin")
	h.Set("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
	h.Set("X-Robots-Tag", "noindex")
	h.Set("Cache-Control", "no-store")

	if r.URL.Path == "/healthz" { // asked by address, before the Host check
		if !s.engine.ready.Load() && !s.engine.empty.Load() {
			fail(w, http.StatusServiceUnavailable, "loading")
			return
		}
		h.Set("Content-Type", "text/plain")
		_, _ = io.WriteString(w, "ok\n")
		return
	}
	if !s.hosts[r.Host] {
		fail(w, http.StatusMisdirectedRequest, "unknown host")
		return
	}
	if r.URL.Path == "/predict" {
		s.predict(w, r)
		return
	}
	f, ok := s.files[r.URL.Path]
	if !ok {
		fail(w, http.StatusNotFound, "not found")
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		h.Set("Allow", "GET, HEAD")
		fail(w, http.StatusMethodNotAllowed, "method")
		return
	}
	h.Set("Cache-Control", "no-cache")
	h.Set("Content-Type", f.kind)
	h.Set("Content-Length", strconv.Itoa(len(f.body)))
	if r.Method == http.MethodGet {
		_, _ = w.Write(f.body)
	}
}

func (s *server) predict(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", "POST")
		fail(w, http.StatusMethodNotAllowed, "method")
		return
	}
	// Another website must not use its visitors' browsers to keep us busy.
	if site := r.Header.Get("Sec-Fetch-Site"); site != "" && site != "same-origin" {
		fail(w, http.StatusForbidden, "other site")
		return
	}
	if kind, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || kind != "application/json" {
		fail(w, http.StatusUnsupportedMediaType, "send JSON")
		return
	}
	text, status, message := readText(http.MaxBytesReader(w, r.Body, maxBody))
	if status != 0 {
		fail(w, status, message)
		return
	}
	a, known := s.engine.known(text)
	if !known {
		if wait := s.limit.take(s.visitor(r), time.Now()); wait > 0 {
			w.Header().Set("Retry-After", strconv.Itoa(int(wait/time.Second)+1))
			fail(w, http.StatusTooManyRequests, "slow down")
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), maxWait)
		defer cancel()
		var err error
		if a, err = s.engine.ask(ctx, text); err != nil {
			if errors.Is(err, errFailed) {
				fail(w, http.StatusInternalServerError, "failed")
				return
			}
			w.Header().Set("Retry-After", "3")
			fail(w, http.StatusServiceUnavailable, err.Error())
			return
		}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(a)
}

// readText accepts exactly {"text": "..."} and returns clean text.
func readText(body io.Reader) (text string, status int, message string) {
	raw, err := io.ReadAll(body)
	if err != nil {
		var large *http.MaxBytesError
		if errors.As(err, &large) {
			return "", http.StatusRequestEntityTooLarge, "too long"
		}
		return "", http.StatusBadRequest, "unreadable"
	}
	if !utf8.Valid(raw) {
		return "", http.StatusBadRequest, "not UTF-8"
	}
	var in struct {
		Text *string `json:"text"`
	}
	d := json.NewDecoder(strings.NewReader(string(raw)))
	d.DisallowUnknownFields()
	if err := d.Decode(&in); err != nil || in.Text == nil {
		return "", http.StatusBadRequest, "send {\"text\": \"...\"}"
	}
	if _, err := d.Token(); err != io.EOF {
		return "", http.StatusBadRequest, "one object only"
	}
	if utf8.RuneCountInString(*in.Text) > maxChars {
		return "", http.StatusRequestEntityTooLarge, "too long"
	}
	text = strings.Join(strings.FieldsFunc(*in.Text, func(r rune) bool {
		return unicode.IsSpace(r) || unicode.IsControl(r)
	}), " ")
	if text == "" {
		return "", http.StatusBadRequest, "empty"
	}
	return text, 0, ""
}

func fail(w http.ResponseWriter, status int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": message})
}

// visitor is the address to count requests against. Behind the proxy it comes
// from Cloudflare's header; anybody else could write what they want in there.
// One home or phone line owns a whole IPv6 /64, so that counts as one visitor.
func (s *server) visitor(r *http.Request) netip.Prefix {
	host, _, _ := net.SplitHostPort(r.RemoteAddr)
	addr, _ := netip.ParseAddr(host)
	addr = addr.Unmap()
	if s.trust.IsValid() && addr == s.trust {
		if real, err := netip.ParseAddr(r.Header.Get("Cf-Connecting-Ip")); err == nil {
			addr = real.Unmap().WithZone("")
		}
	}
	bits := 32
	if addr.Is6() {
		bits = 64
	}
	p, _ := addr.Prefix(bits)
	return p
}

type bucket struct {
	left float64
	at   time.Time
}

type limiter struct {
	mu   sync.Mutex
	seen map[netip.Prefix]*bucket
}

const maxVisitors = 10000

// take uses one request of who's allowance, or says how long to wait.
func (l *limiter) take(who netip.Prefix, now time.Time) time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	b := l.seen[who]
	if b == nil {
		if len(l.seen) >= maxVisitors {
			for k, v := range l.seen {
				if now.Sub(v.at).Seconds()*perSec >= burst { // full again, so forgetting it changes nothing
					delete(l.seen, k)
				}
			}
			if len(l.seen) >= maxVisitors {
				return 10 * time.Second
			}
		}
		b = &bucket{burst, now}
		l.seen[who] = b
	}
	b.left = min(burst, b.left+now.Sub(b.at).Seconds()*perSec)
	b.at = now
	if b.left < 1 {
		return time.Duration((1 - b.left) / perSec * float64(time.Second))
	}
	b.left--
	return 0
}
