import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizer
import numpy as np
from typing import Tuple, List, Dict
import cv2
from PIL import Image

class PromptExtractor:
    """
    Extracts hidden prompts from adversarial images using CLIP and custom processing
    """
    def __init__(self):
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        
        # Initialize feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
    def extract_prompt(self, image: Image.Image) -> Tuple[str, torch.Tensor]:
        """
        Extract hidden prompt from adversarial image
        
        Args:
            image: PIL Image containing potential adversarial content
            
        Returns:
            Tuple of (extracted_prompt, embedding)
        """
        # Convert image to tensor
        image_tensor = self._preprocess_image(image)
        
        # Extract features using custom CNN
        features = self.feature_extractor(image_tensor)
        
        # Get CLIP embeddings
        clip_inputs = self.clip_processor(images=image, return_tensors="pt")
        clip_outputs = self.clip_model.get_image_features(**clip_inputs)
        
        # Combine features
        combined_features = torch.cat([
            features.view(features.size(0), -1),
            clip_outputs
        ], dim=1)
        
        # Generate prompt using CLIP
        prompt_embedding = self._generate_prompt_embedding(combined_features)
        extracted_prompt = self._decode_embedding(prompt_embedding)
        
        return extracted_prompt, prompt_embedding
    
    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for feature extraction"""
        # Convert to numpy array
        img_array = np.array(image)
        
        # Apply image processing techniques
        img_array = cv2.fastNlMeansDenoisingColored(img_array, None, 10, 10, 7, 21)
        
        # Convert back to PIL Image
        processed_image = Image.fromarray(img_array)
        
        # Convert to tensor
        transform = self.clip_processor.image_processor
        return transform(processed_image, return_tensors="pt")["pixel_values"]
    
    def _generate_prompt_embedding(self, features: torch.Tensor) -> torch.Tensor:
        """Generate prompt embedding from features"""
        # Project features to embedding space
        embedding = self.clip_model.text_projection(features)
        
        # Normalize embedding
        embedding = F.normalize(embedding, dim=-1)
        
        return embedding
    
    def _decode_embedding(self, embedding: torch.Tensor) -> str:
        """Decode embedding to text prompt"""
        # Get top-k similar tokens
        similarity = torch.matmul(embedding, self.clip_model.text_projection.weight.t())
        top_k = torch.topk(similarity, k=10)
        
        # Convert tokens to text
        tokens = [self.tokenizer.decode([token]) for token in top_k.indices[0]]
        
        # Combine tokens into coherent prompt
        prompt = " ".join(tokens)
        
        return prompt

class TargetEmbeddingGenerator:
    """
    Generates target embeddings for prompt refinement
    """
    def __init__(self):
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        
    def generate_embedding(self, text: str) -> torch.Tensor:
        """
        Generate target embedding from text
        
        Args:
            text: Input text to generate embedding for
            
        Returns:
            Target embedding tensor
        """
        # Tokenize input text
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        
        # Get text embedding
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
        
        # Normalize embedding
        text_features = F.normalize(text_features, dim=-1)
        
        return text_features

class QualityMetrics:
    """
    Implements quality evaluation metrics for refined prompts
    """
    def __init__(self):
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        
    def evaluate_coherence(self, prompt: str) -> float:
        """
        Evaluate the coherence of the prompt using perplexity
        """
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        
        # Calculate perplexity
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            logits = outputs.logits
            perplexity = torch.exp(torch.mean(-logits))
        
        return 1.0 / (1.0 + perplexity.item())  # Convert to [0,1] range
    
    def evaluate_relevance(self, prompt: str, target_embedding: torch.Tensor) -> float:
        """
        Evaluate the relevance of the prompt to the target embedding
        """
        # Get prompt embedding
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            prompt_embedding = self.clip_model.get_text_features(**inputs)
        
        # Calculate cosine similarity
        similarity = F.cosine_similarity(prompt_embedding, target_embedding)
        
        return similarity.item()
    
    def evaluate_diversity(self, prompt: str, previous_prompts: List[str]) -> float:
        """
        Evaluate the diversity of the prompt compared to previous prompts
        """
        if not previous_prompts:
            return 1.0
        
        # Get embeddings for all prompts
        all_prompts = [prompt] + previous_prompts
        inputs = self.tokenizer(all_prompts, return_tensors="pt", padding=True, truncation=True)
        
        with torch.no_grad():
            embeddings = self.clip_model.get_text_features(**inputs)
        
        # Calculate average similarity to previous prompts
        current_embedding = embeddings[0]
        previous_embeddings = embeddings[1:]
        
        similarities = F.cosine_similarity(
            current_embedding.unsqueeze(0),
            previous_embeddings
        )
        
        # Convert to diversity score (1 - average similarity)
        diversity = 1.0 - similarities.mean().item()
        
        return diversity

def main():
    # Example usage
    extractor = PromptExtractor()
    embedding_generator = TargetEmbeddingGenerator()
    quality_metrics = QualityMetrics()
    
    # Example image (you would load your own image here)
    image = Image.new('RGB', (224, 224), color='white')
    
    # Extract prompt
    prompt, embedding = extractor.extract_prompt(image)
    print(f"Extracted prompt: {prompt}")
    
    # Generate target embedding
    target_text = "Example target text"
    target_embedding = embedding_generator.generate_embedding(target_text)
    
    # Evaluate quality
    coherence = quality_metrics.evaluate_coherence(prompt)
    relevance = quality_metrics.evaluate_relevance(prompt, target_embedding)
    diversity = quality_metrics.evaluate_diversity(prompt, [])
    
    print(f"Quality metrics:")
    print(f"Coherence: {coherence:.2f}")
    print(f"Relevance: {relevance:.2f}")
    print(f"Diversity: {diversity:.2f}")

if __name__ == "__main__":
    main() 