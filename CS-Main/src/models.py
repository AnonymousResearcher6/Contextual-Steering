import numpy as np
import torch
from typing import List, Union
from sentence_transformers import SentenceTransformer, SparseEncoder
import utils  

class ModelWrapper:
    def __init__(self, model_name: str, device: str = None):
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.is_sparse = "splade" in model_name.lower()
        
        # Detect optimal dtype (bfloat16 for stability, float16 for older GPUs)
        self.torch_dtype = utils.get_optimal_dtype()
        print(f"[Model] Loading {model_name} on {self.device} with {self.torch_dtype}...")
        
        if self.is_sparse:
            # Sparse encoders usually require float32 for the sparse operations
            try:
                self.model = SparseEncoder(model_name, device=self.device)
            except Exception as e:
                print(f"[Warning] SparseEncoder failed. Trying ST wrapper: {e}")
                self.model = SentenceTransformer(model_name, device=self.device, trust_remote_code=True)
        else:
            # Dense models: Load with specific torch_dtype to save memory
            model_kwargs = {"torch_dtype": self.torch_dtype}
            if "jina" in model_name:
                model_kwargs["trust_remote_code"] = True
            
            self.model = SentenceTransformer(
                model_name, 
                trust_remote_code=True, 
                device=self.device,
                model_kwargs=model_kwargs 
            )
        
        self.prompt_name = None
        self.manual_prefix = None
        
        if not self.is_sparse:
            if "Qwen" in model_name: self.prompt_name = "query"
            elif "Jasper" in model_name: self.prompt_name = "query"
            elif "e5-mistral" in model_name.lower(): self.prompt_name = "web_search_query"
            elif "SFR" in model_name:
                self.manual_prefix = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "

    def encode(self, texts: Union[str, List[str]], is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str): texts = [texts]
        
        if not self.is_sparse and is_query and self.manual_prefix:
            texts = [self.manual_prefix + t for t in texts]
            
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.torch_dtype): 
                if self.is_sparse:
                    if is_query: embeddings = self.model.encode_query(texts)
                    else: embeddings = self.model.encode_document(texts)
                else:
                    kwargs = {"normalize_embeddings": True, "show_progress_bar": False}
                    
                    if "jina-embeddings-v4" in self.model_name:
                        kwargs["task"] = "retrieval"
                    elif is_query and self.prompt_name:
                        kwargs["prompt_name"] = self.prompt_name

                    embeddings = self.model.encode(texts, **kwargs)

        if isinstance(embeddings, torch.Tensor):
            if embeddings.is_sparse:
                embeddings = embeddings.to_dense()
            # Convert back to float32 (CPU) for saving/calculation stability
            return embeddings.detach().float().cpu().numpy()
            
        if isinstance(embeddings, np.ndarray):
            return embeddings.astype(np.float32)
            
        return np.array(embeddings, dtype=np.float32)