"""JSON API and local static site. The Netlify site uses this same API remotely."""
import inspect
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from algorithms import EXPERIMENTS
import os

app = FastAPI(title='NLP Playground API')
# Public, stateless teaching API. Set ALLOWED_ORIGINS to your Netlify URL in production.
app.add_middleware(CORSMiddleware, allow_origins=os.getenv('ALLOWED_ORIGINS','*').split(','), allow_methods=['GET','POST'], allow_headers=['Content-Type'])

@app.get('/api/health')
def health(): return {'status':'ok'}

@app.post('/api/{experiment}', openapi_extra={'requestBody': {'required': True, 'content': {'application/json': {'schema': {'type': 'object', 'example': {'text': 'red red blue'}}}}}})
async def run(experiment: str, request: Request):
    if experiment not in EXPERIMENTS: raise HTTPException(404,'Unknown experiment')
    # Limit request size before parsing; no code execution or external network access.
    raw=bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw)>60_000: raise HTTPException(413,'Request too large')
    import json
    try:
        p=json.loads(raw)
        if not isinstance(p,dict) or not isinstance(p.get('text'),str): raise ValueError('Provide a text string.')
        if any(isinstance(v,str) and len(v)>8000 for v in p.values()): raise ValueError('Limit each text input to 8,000 characters.')
        if any(not isinstance(v,(str,int,float,bool)) for v in p.values()): raise ValueError('Invalid parameter.')
        # CPU work runs in a thread, not on the async event loop.
        from starlette.concurrency import run_in_threadpool
        fn=EXPERIMENTS[experiment]
        result=await run_in_threadpool(fn,p)
        result['code']=inspect.getsource(fn)
        return result
    except LookupError as exc:
        if isinstance(exc,KeyError): raise HTTPException(400,'Invalid experiment option.') from exc
        raise HTTPException(503,'NLTK data missing. Run the downloader command in README.md.') from exc
    except (ValueError,TypeError,OverflowError) as exc:
        raise HTTPException(400,str(exc)) from exc

frontend=Path(__file__).resolve().parents[1]/'frontend'
if frontend.is_dir(): app.mount('/',StaticFiles(directory=frontend,html=True),name='frontend')
