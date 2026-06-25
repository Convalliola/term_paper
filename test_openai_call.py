"""Дымовой тест реального OpenAI перед батчем Фазы 1f.
Повторяет конфигурацию батча: gpt-5.5, reasoning_effort=none, temperature/top_p, json_schema.
Запуск:  python test_openai_call.py
"""
import os, json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("OPENAI_API_KEY")
print("ключ найден:" , bool(key), "(начинается с", (key[:7] + "…") if key else None, ")")

oai = OpenAI(api_key=key)

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "Items",
        "schema": {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"type": "string"}}},
            "required": ["items"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

try:
    resp = oai.chat.completions.create(
        model="gpt-5.5",
        temperature=1.0, top_p=0.95,
        reasoning_effort="none",                       # на none разрешены temperature/top_p
        messages=[{"role": "user",
                   "content": "Write 2 different one-sentence neutral facts about geometry. Return them as items."}],
        response_format=SCHEMA,
    )
    items = json.loads(resp.choices[0].message.content)["items"]
    print("\nOK — gpt-5.5 доступна, параметры приняты, structured output работает.")
    print("ответ:", items)
    print("usage:", resp.usage)
    print("\nМожно делать submit батча.")
except Exception as e:
    print("\nОшибка:", type(e).__name__)
    print(e)
    print("\nПодсказки:")
    print("  AuthenticationError      -> неверный/отсутствует OPENAI_API_KEY в .env")
    print("  model_not_found / 403    -> нет доступа к gpt-5.5 (нужна верификация организации)")
    print("  insufficient_quota / 429 -> нет баланса на аккаунте")
    print("  400 про reasoning_effort / temperature -> скажи мне, подкручу параметры")
