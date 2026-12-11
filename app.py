"""Serve the offline research interface on the local loopback device."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
from types import SimpleNamespace
from entrypoints import embeddings,scores
from inference import DEFAULT_RELEASE

ROOT=Path(__file__).resolve().parent
EXAMPLES={"WGS":"wgs.tsv","16S":"16s.tsv","ITS":"its.tsv"}
LIMIT=24*1024*1024


def analyze(payload):
    assay=payload["assay"]
    level=payload.get("level","auto")
    task=payload.get("task","tumor-control")
    if assay not in EXAMPLES or level not in {"auto","species","genus"} or task not in {"tumor-control","tumor-site"}:
        raise ValueError("Choose a listed assay, input rank and output.")
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/"abundance.tsv"
        path.write_text(payload["table"],encoding="utf-8")
        args=SimpleNamespace(input=path,assay=assay,orientation="auto",level=level,task=task,release=DEFAULT_RELEASE,
                             source_assay=None,space="auto",attributions=None,top_k=20)
        q=scores(args)
        z=embeddings(args)
        return dict(coverage=q.to_csv(sep="\t",na_rep="NA"),embedding=z.to_csv(sep="\t",na_rep="NA"),
                    n=len(q),matched=int((q.matched_nonzero_taxa>0).sum()),coordinates=int(z.notna().any(axis=0).sum()))


class Handler(BaseHTTPRequestHandler):
    def body(self,status,mime,data):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path=="/":
            return self.body(200,"text/html; charset=utf-8",(ROOT/"offline.html").read_bytes())
        if self.path in {"/example/"+s for s in EXAMPLES}:
            name=EXAMPLES[self.path.rsplit("/",1)[1]]
            return self.body(200,"text/plain; charset=utf-8",(ROOT/"examples"/name).read_bytes())
        self.send_error(404)

    def do_POST(self):
        host=self.headers.get("Host","")
        if host not in {f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"}:
            return self.send_error(403)
        if self.path!="/analyze":return self.send_error(404)
        if self.headers.get("Origin") not in {None,"http://"+host}: return self.send_error(403)
        if self.headers.get_content_type()!="application/json":return self.send_error(415)
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=LIMIT:return self.send_error(413)
            result=analyze(json.loads(self.rfile.read(length)))
            self.body(200,"application/json",json.dumps(result).encode())
        except (ValueError,TypeError,KeyError) as e:
            self.body(400,"application/json",json.dumps({"error":str(e)}).encode())

    def log_message(self,fmt,*args):
        pass


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=7860)
    a=p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",a.port),Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/ in your browser.",flush=True)
        server.serve_forever()
