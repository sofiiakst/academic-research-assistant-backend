from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import report
import uvicorn


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://academic-research-assistant-frontend.vercel.app", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type"],
    allow_credentials=True,

)

app.include_router(report.router)
@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="debug",)