import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import traceback
from urllib.parse import parse_qs, unquote, urlparse

from chem_ai.serving.retro_engine import DEFAULT_CHECKPOINT, RetroService, molecule_svg

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_REQUEST_BYTES = 64 * 1024
LOGGER = logging.getLogger("chem_ai.webui")
PANEL_ASSETS = (
    '<link rel="stylesheet" href="/static/retro_panel.css">\n<script src="/static/retro_panel.js" defer></script>'
)


def render_index_html(web_dir):
    web_dir = Path(web_dir)
    vendor = web_dir / "vendor" / "reactio" / "index.html"
    source = vendor if vendor.is_file() else web_dir / "index.html"
    if not source.is_file():
        raise FileNotFoundError(f"Reactio Draw page not found: {vendor}")
    html = source.read_text(encoding="utf-8")
    style_end = html.find("</style>")
    if style_end == -1:
        if "</head>" in html:
            return html.replace("</head>", PANEL_ASSETS + "\n</head>", 1)
        return PANEL_ASSETS + html
    insert_at = style_end + len("</style>")
    return html[:insert_at] + "\n" + PANEL_ASSETS + html[insert_at:]


CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class WebUIHandler(BaseHTTPRequestHandler):
    server_version = "ChemAIWebUI/0.1"

    def log_message(self, format, *args):
        LOGGER.debug("%s - %s", self.address_string(), format % args)

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status, message, details=None):
        payload = {"error": message}
        if details is not None:
            payload["details"] = details
        self._send_json(status, payload)

    def _serve_file(self, path):
        web_root = self.server.web_dir.resolve()
        try:
            target = path.resolve()
        except OSError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid path")
            return
        if not target.is_relative_to(web_root) or not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "File not found")
            return
        content_type = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, self.server.index_bytes, "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.server.service.status())
            return
        if path == "/api/render":
            query = parse_qs(parsed.query)
            smiles = (query.get("smiles") or [""])[0]
            try:
                width = max(80, min(1200, int((query.get("width") or ["420"])[0])))
                height = max(80, min(1200, int((query.get("height") or ["260"])[0])))
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "width and height must be integers")
                return
            svg = molecule_svg(smiles, width=width, height=height)
            if svg is None:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid SMILES")
                return
            self._send(HTTPStatus.OK, svg.encode("utf-8"), "image/svg+xml; charset=utf-8")
            return
        if path.startswith("/static/"):
            relative = path[len("/static/") :].lstrip("/")
            self._serve_file(self.server.web_dir / relative)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/retrosynthesis":
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is empty or too large")
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be valid JSON")
            return
        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object")
            return
        smiles = payload.get("smiles")
        if not isinstance(smiles, str) or not smiles.strip():
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Please provide a product SMILES")
            return
        beam_size = payload.get("beam_size", self.server.service.default_beam_size)
        if isinstance(beam_size, bool) or not isinstance(beam_size, int):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "beam_size must be an integer")
            return
        try:
            result = self.server.service.predict(smiles.strip(), beam_size=beam_size)
        except ValueError as error:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(error))
            return
        except RuntimeError as error:
            LOGGER.exception("Retrosynthesis inference failed")
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, str(error))
            return
        except Exception as error:  # noqa: BLE001 - surface a JSON error instead of dropping the connection
            LOGGER.error("Unexpected inference error: %s\n%s", error, traceback.format_exc())
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Model inference failed")
            return
        self._send_json(HTTPStatus.OK, result)


class WebUIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, service, web_dir=WEB_DIR):
        self.service = service
        self.web_dir = Path(web_dir)
        self.index_bytes = render_index_html(self.web_dir).encode("utf-8")
        super().__init__(server_address, WebUIHandler)


def build_parser():
    parser = argparse.ArgumentParser(description="Run the local retrosynthesis web UI")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--ood-detector", type=Path)
    parser.add_argument("--refusal-policy", type=Path)
    parser.add_argument("--condition-model", type=Path)
    parser.add_argument("--web-dir", type=Path, default=WEB_DIR)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    service = RetroService(
        checkpoint=args.checkpoint,
        device=args.device,
        beam_size=args.beam_size,
        ood_detector=args.ood_detector,
        refusal_policy=args.refusal_policy,
        condition_model=args.condition_model,
    )
    service.load()
    server = WebUIServer((args.host, args.port), service, args.web_dir)
    print(f"Retrosynthesis WebUI running at http://{args.host}:{args.port}", flush=True)
    print(f"Checkpoint: {args.checkpoint} ({args.device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
