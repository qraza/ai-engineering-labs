from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

PROMPT = """Classify the sentiment of this customer message.

- positive: the customer expresses happiness or praise
- negative: the customer expresses unhappiness or a complaint
- neutral: the customer states a fact or asks a question, with no feeling expressed

Answer with one word only: positive, negative or neutral.

Message: {message}"""


def classify(message: str) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": PROMPT.format(message=message)}],
    )
    # TODO: get the text from the response, then clean it up
    for block in response.content:
        if block.type == "text":
            return block.text.strip().lower()  
    return ""

def main():
    tests_path = Path(__file__).parent / "tests.yaml"
    with open(tests_path) as f:
    	tests = yaml.safe_load(f)

    passes = 0
    for test in tests:
        actual = classify(test["input"])
        if actual == test["expected"]:
            passes += 1
            print(f"PASS  {test['input']}  expected={test['expected']}  got={actual}")
        else:
            print(f"FAIL  {test['input']}  expected={test['expected']}  got={actual}")

    print(f"Score: {passes}/{len(tests)}")


if __name__ == "__main__":
    main()
