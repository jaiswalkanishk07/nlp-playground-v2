
import os
import json
import inspect

import requests
from bs4 import BeautifulSoup
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from algorithms import EXPERIMENTS


app = FastAPI(title='NLP Playground API')


# Allow requests from the Netlify frontend
origins = os.getenv('ALLOWED_ORIGINS', '*').split(',')

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type']
)

@app.get('/api/scrape')
def scrape():

    url = "https://quotes.toscrape.com/"

    try:
        # Download the webpage
        response = requests.get(url, timeout=10)
        response.raise_for_status()

    except requests.RequestException:
        raise HTTPException(502, "Unable to download webpage")

    # Parse the HTML
    soup = BeautifulSoup(response.text, 'html.parser')

    # Find the required HTML elements
    quotes = soup.find_all('span', class_='text')

    # Extract plain text
    text = ""

    for quote in quotes:
        text += quote.get_text(strip=True) + "\n"

    if not text:
        raise HTTPException(502, "No quotes found")

    return {
        "source": url,
        "text": text.strip(),
        "count": len(quotes)
    }

# Check whether the backend is running
@app.get('/api/health')
def health():

    return {'status': 'ok'}


# Receive input and run the requested algorithm
@app.post(
    '/api/{experiment}',
    openapi_extra={
        'requestBody': {
            'required': True,
            'content': {
                'application/json': {
                    'schema': {
                        'type': 'object',
                        'example': {'text': 'red red blue'}
                    }
                }
            }
        }
    }
)
async def run(experiment: str, request: Request):

    if experiment not in EXPERIMENTS:
        raise HTTPException(404, 'Unknown experiment')

    # Prevent excessively large requests
    raw = bytearray()

    async for chunk in request.stream():

        raw.extend(chunk)

        if len(raw) > 60000:
            raise HTTPException(413, 'Request too large')

    try:
        data = json.loads(raw)

        if not isinstance(data, dict) or not isinstance(data.get('text'), str):
            raise ValueError('Provide a text string.')

        for value in data.values():

            if not isinstance(value, (str, int, float, bool)):
                raise ValueError('Invalid parameter.')

            if isinstance(value, str) and len(value) > 8000:
                raise ValueError('Text inputs must be at most 8000 characters.')

        # Select and execute the Python function
        function = EXPERIMENTS[experiment]

        output = await run_in_threadpool(function, data)

        # Include the source code for educational display
        output['code'] = inspect.getsource(function)

        return output

    except KeyError as exc:
        raise HTTPException(400, 'Invalid experiment option.') from exc

    except LookupError as exc:
        raise HTTPException(
            503, 'NLTK data missing. Run the downloader.'
        ) from exc

    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(400, str(exc)) from exc


# Serve frontend during local development
frontend = Path(__file__).resolve().parents[1] / 'frontend'

if frontend.is_dir():
    app.mount(
        '/',
        StaticFiles(directory=frontend, html=True),
        name='frontend'
    )
