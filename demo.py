import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

def create_sample_blood_cell_image(size=(256, 256), cell_type='normal'):
    """
    Create a synthetic blood cell image for demonstration purposes
    
    Args:
        size: Tuple of (width, height)
        cell_type: 'normal' or 'abnormal'
    
    Returns:
        PIL Image object
    """
    
    # Create a white background
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    
    # Add some noise to simulate microscope background
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Create cell parameters based on type
    if cell_type == 'normal':
        # Normal cell: round, uniform, light pink
        center = (size[0]//2, size[1]//2)
        radius = np.random.randint(40, 60)
        color = (np.random.randint(200, 240), np.random.randint(180, 220), np.random.randint(200, 240))
        thickness = -1  # Filled circle
    else:
        # Abnormal cell: irregular shape, darker, larger
        center = (size[0]//2, size[1]//2)
        radius = np.random.randint(60, 80)
        color = (np.random.randint(150, 200), np.random.randint(100, 150), np.random.randint(150, 200))
        thickness = -1
    
    # Draw the main cell body
    cv2.circle(img, center, radius, color, thickness)
    
    # Add nucleus for abnormal cells
    if cell_type == 'abnormal':
        nucleus_radius = radius // 3
        nucleus_color = (np.random.randint(100, 150), np.random.randint(50, 100), np.random.randint(100, 150))
        cv2.circle(img, center, nucleus_radius, nucleus_color, -1)
    
    # Add some texture and variation
    for _ in range(10):
        x = np.random.randint(0, size[0])
        y = np.random.randint(0, size[1])
        small_radius = np.random.randint(2, 8)
        small_color = tuple(np.random.randint(0, 255, 3))
        cv2.circle(img, (x, y), small_radius, small_color, -1)
    
    # Convert to PIL Image
    pil_img = Image.fromarray(img)
    
    return pil_img

def save_sample_images():
    """Create and save sample blood cell images"""
    
    # Create normal blood cell
    normal_cell = create_sample_blood_cell_image(size=(256, 256), cell_type='normal')
    normal_cell.save('sample_normal_cell.png')
    print("Saved: sample_normal_cell.png")
    
    # Create abnormal blood cell
    abnormal_cell = create_sample_blood_cell_image(size=(256, 256), cell_type='abnormal')
    abnormal_cell.save('sample_abnormal_cell.png')
    print("Saved: sample_abnormal_cell.png")
    
    # Create a comparison image
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(normal_cell)
    axes[0].set_title('Normal Blood Cell')
    axes[0].axis('off')
    
    axes[1].imshow(abnormal_cell)
    axes[1].set_title('Abnormal Blood Cell')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Saved: sample_comparison.png")
    print("\nSample images created successfully!")
    print("You can now use these images to test the Streamlit application.")

if __name__ == "__main__":
    save_sample_images() 