import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")


def create_groq_client():
    """Create a Groq client from environment variables."""
    groq_api_key = os.getenv("GROQ_API_KEY")

    client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")

    return client


INSTRUCTIONS = """
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
"""

PROMPT_TEMPLATE = """
QUESTION: {question}

CONTEXT:
{context}
""".strip()


class RAGBase:
    def __init__(
        self,
        index,
        llm_client,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model="llama-3.3-70b-versatile",
    ):
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model

    def search(self, query, num_results=5):
        return self.index.search(query, num_results=num_results)

    def build_context(self, search_results):
        lines = []

        for doc in search_results:
            lines.append(doc["filename"])
            lines.append(doc["content"])
            lines.append("")

        return "\n".join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(question=query, context=context)

    def llm(self, prompt):
        input_messages = [
            {"role": "developer", "content": self.instructions},
            {"role": "user", "content": prompt},
        ]

        response = self.llm_client.chat.completions.create(
            model=self.model, messages=input_messages
        )

        return response

    def rag(self, query):
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        response = self.llm(prompt)
        return response.choices[0].message.content


class RAGTraced(RAGBase):
    def __init__(
        self,
        index,
        llm_client,
        tracer,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model="openai/gpt-oss-120b",
    ):
        super().__init__(index, llm_client, instructions, prompt_template, model)
        # if tracer is None:
        #     from opentelemetry import trace

        #     tracer = trace.get_tracer("llm-zoomcamp")
        self.tracer = tracer

    def search(self, query, num_results=5):
        with self.tracer.start_as_current_span("search") as span:
            span.set_attribute("query", query)
            results = super().search(query, num_results)
            span.set_attribute("num_results", len(results))
            return results

    def _calculate_cost(self, input_tokens, output_tokens):
        # Estimates based on standard pricing per 1,000,000 tokens
        model = self.model.lower()
        if "llama-3.3-70b" in model:
            price_in = 0.59
            price_out = 0.79
        elif "gpt-oss-120b" in model:
            price_in = 0.60
            price_out = 0.80
        elif "llama-3.1-8b" in model:
            price_in = 0.05
            price_out = 0.08
        else:
            price_in = 0.15
            price_out = 0.60
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

    def llm(self, prompt):
        with self.tracer.start_as_current_span("llm") as span:
            span.set_attribute("prompt_length", len(prompt))
            response = super().llm(prompt)
            span.set_attribute(
                "response_length", len(response.choices[0].message.content)
            )
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            cost = self._calculate_cost(input_tokens, output_tokens)

            span.set_attribute("input_tokens", input_tokens)
            span.set_attribute("output_tokens", output_tokens)
            span.set_attribute("cost", cost)
            return response

    def rag(self, query):
        with self.tracer.start_as_current_span("rag") as span:
            span.set_attribute("query", query)
            search_results = self.search(query)
            prompt = self.build_prompt(query, search_results)
            response = self.llm(prompt)
            span.set_attribute(
                "response_length", len(response.choices[0].message.content)
            )
            return response.choices[0].message.content
