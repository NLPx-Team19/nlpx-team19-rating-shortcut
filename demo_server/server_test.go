package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"net/http/httptest"
	"net/netip"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type fake struct {
	calls *atomic.Int32
	hold  chan struct{}
}

func (f fake) ask(text string, _ time.Duration) (answer, error) {
	f.calls.Add(1)
	if f.hold != nil {
		<-f.hold
	}
	if strings.Contains(text, "crash") {
		return answer{}, errors.New("process ended")
	}
	return answer{0.25, 0.75}, nil
}
func (fake) close() {}

func setup(t *testing.T, hold chan struct{}, trust string) (*server, *atomic.Int32) {
	calls := new(atomic.Int32)
	e := newEngine(func() (model, error) { return fake{calls, hold}, nil })
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go e.run(ctx)
	for !e.ready.Load() {
		time.Sleep(time.Millisecond)
	}
	s, err := newServer(e, []string{"demo.test"}, trust)
	if err != nil {
		t.Fatal(err)
	}
	return s, calls
}

func send(s *server, method, path, body string, header ...string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, "http://demo.test"+path, strings.NewReader(body))
	r.Header.Set("Content-Type", "application/json")
	for i := 0; i < len(header); i += 2 {
		if header[i] == "Host" {
			r.Host = header[i+1]
		} else if header[i] == "Remote" {
			r.RemoteAddr = header[i+1]
		} else {
			r.Header.Set(header[i], header[i+1])
		}
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, r)
	return w
}

func TestWhatIsAnswered(t *testing.T) {
	s, _ := setup(t, nil, "")
	long := strings.Repeat("a", maxChars)
	for _, c := range []struct {
		method, path, body string
		header             []string
		want               int
	}{
		{"GET", "/", "", nil, 200}, {"HEAD", "/", "", nil, 200}, {"GET", "/app.js", "", nil, 200},
		{"GET", "/examples.json", "", nil, 200}, {"POST", "/", "", nil, 405},
		{"GET", "/server.go", "", nil, 404}, {"GET", "/ui/", "", nil, 404}, {"GET", "/../etc/passwd", "", nil, 404},
		{"GET", "/%2e%2e/etc/passwd", "", nil, 404}, {"GET", "/", "", []string{"Host", "evil.test"}, 421},
		{"GET", "/healthz", "", []string{"Host", "10.0.0.1:8080"}, 200},
		{"POST", "/predict", `{"text":"fine"}`, nil, 200}, {"GET", "/predict", "", nil, 405},
		{"POST", "/predict", `{"text":"` + long + `"}`, nil, 200},
		{"POST", "/predict", `{"text":"` + long + `a"}`, nil, 413},
		{"POST", "/predict", `{"text":"` + strings.Repeat("a", maxBody) + `"}`, nil, 413},
		{"POST", "/predict", `{"text":" \n\t\u0000 "}`, nil, 400}, {"POST", "/predict", `{}`, nil, 400},
		{"POST", "/predict", `{"text":null}`, nil, 400}, {"POST", "/predict", `{"text":["a"]}`, nil, 400},
		{"POST", "/predict", `{"text":"a","x":1}`, nil, 400}, {"POST", "/predict", `{"text":"a"}{}`, nil, 400},
		{"POST", "/predict", "{\"text\":\"\xff\"}", nil, 400}, {"POST", "/predict", strings.Repeat("[", 20000), nil, 400},
		{"POST", "/predict", `{"text":"a"}`, []string{"Content-Type", "text/plain"}, 415},
		{"POST", "/predict", `{"text":"a"}`, []string{"Sec-Fetch-Site", "cross-site"}, 403},
		{"POST", "/predict", `{"text":"a"}`, []string{"Sec-Fetch-Site", "same-origin"}, 200},
	} {
		w := send(s, c.method, c.path, c.body, c.header...)
		if w.Code != c.want {
			t.Errorf("%s %s %.40q %v: %d, want %d", c.method, c.path, c.body, c.header, w.Code, c.want)
		}
		if w.Header().Get("Content-Security-Policy") == "" || w.Header().Get("X-Content-Type-Options") != "nosniff" {
			t.Errorf("%s %s: safety headers missing", c.method, c.path)
		}
		if strings.Contains(w.Body.String(), "aaaa") {
			t.Errorf("%s: the answer repeats the visitor's text", c.path)
		}
	}
}

// Both versions of the demo show the same page style and the same reviews.
func TestSameLookAsTheBrowserVersion(t *testing.T) {
	for _, name := range []string{"style.css", "examples.json", "bricolage.woff2"} {
		theirs, err := os.ReadFile("../demo_web/ui/" + name)
		if errors.Is(err, fs.ErrNotExist) {
			t.Skip("only this folder is here")
		}
		ours, _ := uiFiles.ReadFile("ui/" + name)
		if err != nil || !bytes.Equal(ours, theirs) {
			t.Errorf("copy demo_web/ui/%s to demo_server/ui/", name)
		}
	}
}

func TestTextIsCleanedBeforeTheModel(t *testing.T) {
	got, status, _ := readText(strings.NewReader(`{"text":"  a\u0000\u001b[31m\r\n\tb  \u2028 c "}`))
	if status != 0 || got != "a [31m b c" {
		t.Fatalf("%q %d", got, status)
	}
}

func TestVisitorsAreLimitedOneByOne(t *testing.T) {
	s, _ := setup(t, nil, "10.0.0.9")
	ask := func(i int, header ...string) int {
		return send(s, "POST", "/predict", fmt.Sprintf(`{"text":"t%d"}`, i), header...).Code
	}
	proxy := func(ip string) []string { return []string{"Remote", "10.0.0.9:1", "Cf-Connecting-Ip", ip} }
	for i := range burst {
		if c := ask(i, proxy("2001:db8::1")...); c != 200 {
			t.Fatalf("request %d: %d", i, c)
		}
	}
	if c := ask(1000, proxy("2001:db8::ffff")...); c != 429 {
		t.Errorf("same /64 went on: %d", c)
	}
	if c := ask(1, proxy("2001:db8::1")...); c != 200 {
		t.Errorf("a known answer costs nothing: %d", c)
	}
	if c := ask(1001, proxy("192.0.2.1")...); c != 200 {
		t.Errorf("another visitor was stopped: %d", c)
	}
	// Not our proxy: the header is a claim, not a fact.
	for i := range burst + 1 {
		c := ask(2000+i, "Remote", "198.51.100.7:1", "Cf-Connecting-Ip", fmt.Sprintf("203.0.113.%d", i))
		if (c == 429) != (i == burst) {
			t.Fatalf("faked address, request %d: %d", i, c)
		}
	}
}

func TestLimiterTableStaysSmall(t *testing.T) {
	l := limiter{seen: map[netip.Prefix]*bucket{}}
	now := time.Now()
	for i := range maxVisitors + 500 {
		l.take(netip.PrefixFrom(netip.AddrFrom4([4]byte{9, byte(i >> 16), byte(i >> 8), byte(i)}), 32), now)
	}
	if len(l.seen) > maxVisitors {
		t.Fatal(len(l.seen))
	}
	if l.take(netip.MustParsePrefix("1.1.1.1/32"), now.Add(time.Hour)) != 0 {
		t.Fatal("old visitors were never forgotten")
	}
}

func TestQueueIsBounded(t *testing.T) {
	hold := make(chan struct{})
	s, _ := setup(t, hold, "")
	codes := make(chan int, 60)
	for i := range 60 {
		go func() {
			codes <- send(s, "POST", "/predict", fmt.Sprintf(`{"text":"q%d"}`, i), "Remote", fmt.Sprintf("192.0.2.%d:1", i)).Code
		}()
	}
	busy := 0
	for range 60 - queueLength - 1 {
		if c := <-codes; c == 503 {
			busy++
		} else {
			t.Fatal(c)
		}
	}
	close(hold)
	for range queueLength + 1 {
		if c := <-codes; c != 200 {
			t.Fatal(c)
		}
	}
	if busy != 60-queueLength-1 {
		t.Fatal(busy)
	}
}

func TestACrashHurtsOneVisitorOnly(t *testing.T) {
	s, _ := setup(t, nil, "")
	if c := send(s, "POST", "/predict", `{"text":"crash"}`).Code; c != 500 {
		t.Fatal(c)
	}
	for range 200 {
		if send(s, "POST", "/predict", `{"text":"next"}`).Code == 200 {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("did not come back")
}

func TestTheCacheKeepsNoTextAndForgets(t *testing.T) {
	e := newEngine(nil)
	for i := range cacheSize + 10 {
		e.remember(fmt.Sprint(i), answer{})
	}
	if _, old := e.known("0"); old || len(e.cache) != cacheSize || len(e.order) != cacheSize {
		t.Fatal(len(e.cache), len(e.order))
	}
}

func FuzzReadText(f *testing.F) {
	f.Add(`{"text":"a <br /> b 1/10"}`)
	f.Fuzz(func(t *testing.T, body string) {
		text, status, _ := readText(strings.NewReader(body))
		if (status == 0) != (text != "") || len(text) > maxBody || strings.ContainsAny(text, "\x00\n\r\x1b") {
			t.Fatalf("%q -> %q %d", body, text, status)
		}
	})
}

// A new deployment starts with an empty folder: healthy, but no answers.
func TestEmptyFolder(t *testing.T) {
	folder := t.TempDir()
	e := newEngine(func() (model, error) { return startWorker("/bin/false", "", folder, "1") })
	ctx, stop := context.WithCancel(context.Background())
	go e.run(ctx)
	defer func() { stop(); e.wait() }()
	for i := 0; i < 100 && !e.empty.Load(); i++ {
		time.Sleep(10 * time.Millisecond)
	}
	if !e.empty.Load() {
		t.Fatal("an empty folder was not noticed")
	}
	if _, err := e.ask(ctx, "a film"); err != errLoading {
		t.Fatalf("got %v", err)
	}
}
