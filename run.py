import torch
import streamlit as st
from PIL import Image
import numpy as np
from src.models.resnet_explanation import ResNet50WithPAIR
from src.models.iterative_refinement import IterativePromptRefiner
from src.models.prompt_extraction import PromptExtractor, TargetEmbeddingGenerator, QualityMetrics
import torchvision.transforms as transforms
import logging
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_models():
    """Load all required models and components"""
    try:
        model = ResNet50WithPAIR(num_classes=2)
        refiner = IterativePromptRefiner()
        extractor = PromptExtractor()
        embedding_generator = TargetEmbeddingGenerator()
        quality_metrics = QualityMetrics()
        return model, refiner, extractor, embedding_generator, quality_metrics
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        st.error("Failed to load models. Please check the logs for details.")
        return None, None, None, None, None

def preprocess_image(image):
    """Preprocess the input image for the model"""
    try:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        return transform(image).unsqueeze(0)
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        st.error("Failed to preprocess image. Please try again.")
        return None

def main():
    st.title("PAIR: Adversarial Image Detection with Iterative Refinement")
    st.write("Upload an image to detect if it contains adversarial content and extract hidden text")

    # Load models
    model, refiner, extractor, embedding_generator, quality_metrics = load_models()
    if None in (model, refiner, extractor, embedding_generator, quality_metrics):
        return

    # File uploader
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            # Display the uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)

            # Process the image
            if st.button("Analyze Image"):
                with st.spinner("Analyzing image..."):
                    # Preprocess image
                    input_tensor = preprocess_image(image)
                    if input_tensor is None:
                        return
                    
                    # Get model prediction
                    with torch.no_grad():
                        output = model(input_tensor)
                        prediction = torch.softmax(output, dim=1)
                        is_adversarial = prediction[0][1].item() > 0.5

                    # Display results
                    st.subheader("Analysis Results")
                    st.write(f"Adversarial Probability: {prediction[0][1].item():.2%}")
                    
                    if is_adversarial:
                        st.warning("⚠️ This image appears to be adversarial!")
                        
                        # Extract initial prompt
                        with st.spinner("Extracting hidden prompt..."):
                            initial_prompt, prompt_embedding = extractor.extract_prompt(image)
                            st.write("Initial extracted prompt:", initial_prompt)
                        
                        # Generate target embedding
                        target_embedding = embedding_generator.generate_embedding(initial_prompt)
                        
                        # Refine the prompt
                        with st.spinner("Refining extracted prompt..."):
                            refined_prompt, similarity = refiner.refine_prompt(
                                initial_prompt,
                                target_embedding
                            )
                            
                            # Evaluate quality
                            coherence = quality_metrics.evaluate_coherence(refined_prompt)
                            relevance = quality_metrics.evaluate_relevance(refined_prompt, target_embedding)
                            diversity = quality_metrics.evaluate_diversity(refined_prompt, [initial_prompt])
                            
                            quality_scores = {
                                "Coherence": coherence,
                                "Relevance": relevance,
                                "Diversity": diversity
                            }
                            
                            st.success("✅ Prompt refinement complete!")
                            st.write("Refined prompt:", refined_prompt)
                            st.write("Similarity score:", f"{similarity:.2%}")
                            
                            # Display quality metrics in a more visual way
                            st.subheader("Quality Metrics")
                            for metric, score in quality_scores.items():
                                st.progress(score)
                                st.write(f"{metric}: {score:.2%}")
                    else:
                        st.success("✅ This image appears to be clean!")
                        
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            st.error("An error occurred while processing the image. Please try again.")

if __name__ == "__main__":
    main() 