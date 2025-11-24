import math
from typing import List, Sequence, Optional, Dict, Any

import requests


class EmbeddingsClient:
    def __init__(
        self,
        endpoint_url: str,
        model: str,
        normalize: bool = True,
        timeout: float = 30.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model = model
        self.normalize = normalize
        self.timeout = timeout
        self.session = requests.Session()
        self.headers: Dict[str, str] = {"Content-Type": "application/json"}
        if extra_headers:
            self.headers.update(extra_headers)

    def get_embedding_batch(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
            
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": list(texts),
            "normalize": self.normalize,
        }

        response = self.session.post(
            self.endpoint_url,
            json=payload,
            headers=self.headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        if "data" not in data:
            raise ValueError(f"Unexpected response format: {data}")
        embeddings: List[List[float]] = [item["embedding"] for item in data["data"]]


        return embeddings

    def get_embeddings(self, text: str) -> List[float]:
        embeddings = self.get_embedding_batch([text])
        if not embeddings:
            raise ValueError("No embedding returned for the given text.")
        return embeddings[0]

    
if __name__ == "__main__":
    client = EmbeddingsClient(
        endpoint_url="http://10.9.8.64:8080/v1/embeddings",
        model="Alibaba-NLP/gte-large-en-v1.5",
        normalize=True,
    )

    print(client.get_embedding_batch(["Hello, world!"]))
    print(client.get_embeddings("Hello, world!"))