import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Optional
import numpy as np
from transformers import GPT2Tokenizer, GPT2LMHeadModel

class IterativePromptRefiner:
    """
    Implements iterative refinement of prompts after jailbreaking detection
    """
    def __init__(
        self,
        model_name: str = "gpt2",
        max_iterations: int = 5,
        learning_rate: float = 1e-4,
        temperature: float = 0.7
    ):
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        
    def refine_prompt(
        self,
        initial_prompt: str,
        target_embedding: torch.Tensor,
        similarity_threshold: float = 0.8
    ) -> Tuple[str, float]:
        """
        Iteratively refine the prompt to better match the target embedding
        
        Args:
            initial_prompt: The initial prompt to refine
            target_embedding: The target embedding to match
            similarity_threshold: Threshold for considering refinement complete
            
        Returns:
            Tuple of (refined_prompt, final_similarity_score)
        """
        current_prompt = initial_prompt
        best_similarity = 0.0
        best_prompt = current_prompt
        
        for iteration in range(self.max_iterations):
            # Tokenize current prompt
            inputs = self.tokenizer(current_prompt, return_tensors="pt")
            
            # Get current embedding
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
                current_embedding = outputs.hidden_states[-1].mean(dim=1)
            
            # Calculate similarity
            similarity = torch.cosine_similarity(
                current_embedding, 
                target_embedding.unsqueeze(0)
            ).item()
            
            # Update best result
            if similarity > best_similarity:
                best_similarity = similarity
                best_prompt = current_prompt
            
            # Check if we've reached the threshold
            if similarity >= similarity_threshold:
                break
                
            # Generate refined prompt
            current_prompt = self._generate_refined_prompt(
                current_prompt,
                target_embedding,
                similarity
            )
            
        return best_prompt, best_similarity
    
    def _generate_refined_prompt(
        self,
        current_prompt: str,
        target_embedding: torch.Tensor,
        current_similarity: float
    ) -> str:
        """
        Generate a refined version of the prompt
        """
        # Tokenize current prompt
        inputs = self.tokenizer(current_prompt, return_tensors="pt")
        
        # Calculate gradient for refinement
        self.optimizer.zero_grad()
        outputs = self.model(**inputs, output_hidden_states=True)
        current_embedding = outputs.hidden_states[-1].mean(dim=1)
        
        # Calculate loss
        loss = 1 - torch.cosine_similarity(
            current_embedding,
            target_embedding.unsqueeze(0)
        )
        
        # Backpropagate
        loss.backward()
        self.optimizer.step()
        
        # Generate new prompt
        with torch.no_grad():
            new_tokens = self.model.generate(
                **inputs,
                max_length=len(inputs["input_ids"][0]) + 10,
                temperature=self.temperature,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        return self.tokenizer.decode(new_tokens[0], skip_special_tokens=True)
    
    def batch_refine_prompts(
        self,
        prompts: List[str],
        target_embeddings: torch.Tensor,
        similarity_threshold: float = 0.8
    ) -> List[Tuple[str, float]]:
        """
        Refine multiple prompts in batch
        
        Args:
            prompts: List of initial prompts
            target_embeddings: Batch of target embeddings
            similarity_threshold: Threshold for considering refinement complete
            
        Returns:
            List of tuples containing (refined_prompt, final_similarity_score)
        """
        results = []
        for prompt, target_embedding in zip(prompts, target_embeddings):
            refined_prompt, similarity = self.refine_prompt(
                prompt,
                target_embedding,
                similarity_threshold
            )
            results.append((refined_prompt, similarity))
        return results

class PromptQualityEvaluator:
    """
    Evaluates the quality of refined prompts
    """
    def __init__(self):
        self.metrics = {
            "coherence": self._evaluate_coherence,
            "relevance": self._evaluate_relevance,
            "diversity": self._evaluate_diversity
        }
    
    def evaluate_prompt(
        self,
        prompt: str,
        target_embedding: torch.Tensor
    ) -> dict:
        """
        Evaluate the quality of a refined prompt
        """
        scores = {}
        for metric_name, metric_fn in self.metrics.items():
            scores[metric_name] = metric_fn(prompt, target_embedding)
        return scores
    
    def _evaluate_coherence(self, prompt: str, target_embedding: torch.Tensor) -> float:
        """
        Evaluate the coherence of the prompt
        """
        # Implement coherence evaluation logic
        return 0.0
    
    def _evaluate_relevance(self, prompt: str, target_embedding: torch.Tensor) -> float:
        """
        Evaluate the relevance of the prompt to the target
        """
        # Implement relevance evaluation logic
        return 0.0
    
    def _evaluate_diversity(self, prompt: str, target_embedding: torch.Tensor) -> float:
        """
        Evaluate the diversity of the prompt
        """
        # Implement diversity evaluation logic
        return 0.0

def main():
    # Example usage
    refiner = IterativePromptRefiner()
    evaluator = PromptQualityEvaluator()
    
    # Example prompt and target embedding
    initial_prompt = "This is a test prompt for refinement"
    target_embedding = torch.randn(768)  # Example embedding dimension
    
    # Refine prompt
    refined_prompt, similarity = refiner.refine_prompt(
        initial_prompt,
        target_embedding
    )
    
    # Evaluate quality
    quality_scores = evaluator.evaluate_prompt(
        refined_prompt,
        target_embedding
    )
    
    print(f"Initial prompt: {initial_prompt}")
    print(f"Refined prompt: {refined_prompt}")
    print(f"Similarity score: {similarity:.4f}")
    print("Quality scores:", quality_scores)

if __name__ == "__main__":
    main() 