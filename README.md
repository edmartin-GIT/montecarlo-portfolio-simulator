# Monte Carlo portfolio simulator

Simulates the range of outcomes for a stock portfolio from its price history.
Live at https://montecarlo.curiositylogic.cloud

- `app.py`: FastAPI server. `POST /api/simulate` returns the results as JSON.
- `simulation.py`: the maths. `market_data.py`: Yahoo Finance prices, cached for an hour.
- `static/`: the web page (plain HTML, CSS and JavaScript, no build step).

## Run locally

    pip install -r requirements-dev.txt
    uvicorn app:app --reload
    pytest

## Deploy

`docker-compose.yml` runs the commit named in `APP_REF` behind the server's Traefik.
Push a commit, set `APP_REF` to its full SHA, and redeploy the `montecarlo` project.
