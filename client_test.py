import asyncio
from my_env import EmailTriageEnv, EmailAction

async def main():
    async with EmailTriageEnv(base_url="http://localhost:8000") as client:
        result = await client.reset()
        print("📩 Email:", result.observation.email_text)

        result = await client.step(EmailAction(label="SPAM"))
        print("🎯 Reward:", result.reward)

asyncio.run(main())