import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from string import Template
from urllib.parse import parse_qs, urlsplit

from detector import BASE_DIR, classify, load_model


def print_result(result):
    print(f"\nPrediction: {result['label'].capitalize()}")
    print(result["explanation"])
    print("\nRETRIEVED EVIDENCE")
    for row in result["evidence"]:
        print(f"\nSentence {row['sentence']} | Similarity {row['similarity']:.2f}")
        print(row["text"])


def run_cli():
    model = load_model()
    while True:
        try:
            headline = input("\nEnter a headline (or type 'exit' to quit): ").strip()
            if headline.lower() == "exit":
                break
            print("Paste the article. Enter a blank line when finished:")
            lines = []
            while True:
                line = input()
                if not line.strip():
                    break
                lines.append(line)
            print_result(classify(headline, "\n".join(lines), model))
        except ValueError as error:
            print(f"Error: {error}")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break


def render_page(headline="", article="", result=None, error=""):
    evidence = []
    if result:
        for row in result["evidence"]:
            evidence.append(
                f'<li><small>Sentence {row["sentence"]} · Similarity {row["similarity"]:.2f}</small>'
                f'<blockquote>{escape(row["text"])}</blockquote></li>'
            )
    label = result["label"] if result else ""
    template = Template((BASE_DIR / "index.html").read_text(encoding="utf-8"))
    return template.substitute(
        headline=escape(headline), article=escape(article), error=escape(error),
        error_hidden="" if error else "hidden", empty_hidden="hidden" if result else "",
        output_hidden="" if result else "hidden", verdict=escape(label.capitalize()),
        verdict_class={"partially supported": "partial", "potentially misleading": "misleading"}.get(label, ""),
        explanation=escape(result["explanation"]) if result else "", evidence="".join(evidence)
    )


class HeadlineHandler(BaseHTTPRequestHandler):
    def send_content(self, content, content_type="text/html; charset=utf-8", status=200):
        data = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self.send_content(render_page())
        elif path in ("/style.css", "/presentation.html"):
            content_type = "text/css; charset=utf-8" if path.endswith(".css") else "text/html; charset=utf-8"
            self.send_content((BASE_DIR / path[1:]).read_text(encoding="utf-8"), content_type)
        else:
            self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/analyze":
            self.send_error(404)
            return
        headline, article = "", ""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 2_000_000:
                self.send_error(413, "Article is too large")
                return
            form = parse_qs(self.rfile.read(length).decode("utf-8"), max_num_fields=10)
            headline = form.get("headline", [""])[0]
            article = form.get("article", [""])[0]
            if len(headline) > 1000 or len(article) > 150000:
                raise ValueError("Use at most 1,000 characters for the headline and 150,000 for the article.")
            result = classify(headline, article, self.server.model)
        except ValueError as error:
            self.send_content(render_page(headline, article, error=str(error)), status=400)
            return
        self.send_content(render_page(headline, article, result))


def run_server(port):
    with ThreadingHTTPServer(("127.0.0.1", port), HeadlineHandler) as server:
        server.model = load_model()
        print(f"Open http://127.0.0.1:{server.server_port} in your browser.", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


def main():
    parser = argparse.ArgumentParser(description="Compare a headline with its article.")
    parser.add_argument("--web", action="store_true", help="Run the browser interface")
    parser.add_argument("--port", type=int, default=8000, help="Browser interface port (default: 8000)")
    args = parser.parse_args()
    if args.web:
        run_server(args.port)
    else:
        run_cli()


if __name__ == "__main__":
    main()
