import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class ResNet50FeatureExtractor(nn.Module):
    """
    Detailed implementation of ResNet50 feature extraction for PAIR method
    """
    def __init__(self, pretrained=True):
        super(ResNet50FeatureExtractor, self).__init__()
        
        # Load pre-trained ResNet50
        self.resnet50 = models.resnet50(pretrained=pretrained)
        
        # Remove the last fully connected layer
        self.feature_extractor = nn.Sequential(*list(self.resnet50.children())[:-1])
        
        # Freeze the pre-trained layers
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        return self.feature_extractor(x)

class ResNet50WithPAIR(nn.Module):
    """
    Complete implementation of ResNet50 with PAIR method integration
    """
    def __init__(self, num_classes=2):
        super(ResNet50WithPAIR, self).__init__()
        
        # ResNet50 feature extractor
        self.resnet = ResNet50FeatureExtractor(pretrained=True)
        
        # Perturbation analysis layers
        self.perturbation_net = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(2048 + 256, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # Extract features using ResNet50
        features = self.resnet(x)
        
        # Apply perturbation analysis
        perturbation_features = self.perturbation_net(features)
        
        # Flatten features
        features = features.view(features.size(0), -1)
        perturbation_features = perturbation_features.view(perturbation_features.size(0), -1)
        
        # Concatenate features
        combined_features = torch.cat([features, perturbation_features], dim=1)
        
        # Classification
        output = self.classifier(combined_features)
        
        return output

def explain_resnet50_architecture():
    """
    Print detailed explanation of ResNet50 architecture
    """
    print("ResNet50 Architecture in PAIR Method:")
    print("\n1. Basic Structure:")
    print("   - 50 layers deep")
    print("   - Uses residual connections")
    print("   - Pre-trained on ImageNet")
    
    print("\n2. Main Components:")
    print("   - Initial 7x7 convolution")
    print("   - 4 stages of residual blocks")
    print("   - Global average pooling")
    print("   - Final fully connected layer (removed in our implementation)")
    
    print("\n3. Feature Extraction:")
    print("   - Input size: 224x224x3")
    print("   - Output feature map: 2048 channels")
    print("   - Spatial dimensions: 7x7")
    
    print("\n4. Integration with PAIR:")
    print("   - Used as backbone for feature extraction")
    print("   - Features combined with perturbation analysis")
    print("   - Custom classification head added")
    
    print("\n5. Key Benefits:")
    print("   - Strong feature extraction capabilities")
    print("   - Pre-trained weights for better performance")
    print("   - Residual connections for better gradient flow")
    print("   - Proven architecture for image analysis")

def get_resnet50_feature_maps(model, x):
    """
    Extract and return intermediate feature maps from ResNet50
    """
    features = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output
        return hook
    
    # Register hooks for each stage
    model.resnet.resnet50.layer1.register_forward_hook(hook_fn('layer1'))
    model.resnet.resnet50.layer2.register_forward_hook(hook_fn('layer2'))
    model.resnet.resnet50.layer3.register_forward_hook(hook_fn('layer3'))
    model.resnet.resnet50.layer4.register_forward_hook(hook_fn('layer4'))
    
    # Forward pass
    _ = model(x)
    
    return features

if __name__ == "__main__":
    # Print architecture explanation
    explain_resnet50_architecture()
    
    # Example usage
    model = ResNet50WithPAIR()
    print("\nModel Summary:")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}") 