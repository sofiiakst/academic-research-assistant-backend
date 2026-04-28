import httpx
from config import settings

async def convex_query(path: str, args: dict):
    async with httpx.AsyncClient() as client:
        res = await client.post(
            f"{settings.convex_url}/api/query",
            headers={"Content-Type": "application/json"},
            json={
                "path": path,
                "args": args,
                "format": "json",
                "adminKey": settings.convex_deploy_key,  # ← auth goes in body
            },
        )
        if not res.is_success:
            print(f"Convex query failed: {res.status_code} — {res.text}")
        res.raise_for_status()
        return res.json().get("value")

async def convex_mutation(path: str, args: dict):
    async with httpx.AsyncClient() as client:
        res = await client.post(
            f"{settings.convex_url}/api/mutation",
            headers={"Content-Type": "application/json"},
            json={
                "path": path,
                "args": args,
                "format": "json",
                "adminKey": settings.convex_deploy_key,  # ← auth goes in body
            },
        )
        if not res.is_success:
            print(f"Convex mutation failed: {res.status_code} — {res.text}")
        res.raise_for_status()
        return res.json().get("value")