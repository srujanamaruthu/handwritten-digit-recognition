import os
from PIL import Image, ImageDraw

def generate_digit_image(filename="test_custom_digit.png"):
    """
    Generates a synthetic handwritten digit '3' to test the prediction pipeline.
    """
    # Create a 280x280 black image (same size as canvas)
    img = Image.new('L', (280, 280), color=0)
    draw = ImageDraw.Draw(img)
    
    # Draw a digit '3' using a series of overlapping smooth circles or lines
    # Coordinates approximating drawing '3'
    points = [
        (80, 70), (120, 60), (160, 70), (190, 100), (170, 140), (130, 145), # Top arc
        (170, 150), (200, 180), (190, 220), (140, 240), (90, 230)            # Bottom arc
    ]
    
    # Draw lines connecting these points with a thick brush (width=18, like canvas)
    for i in range(len(points) - 1):
        draw.line([points[i], points[i+1]], fill=255, width=18, joint='round')
        
    # Also draw overlapping circles at coordinates to make joints completely smooth
    for pt in points:
        r = 9
        draw.ellipse([pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r], fill=255)
        
    img.save(filename)
    print(f"Synthetic digit '3' image successfully generated and saved to {filename}")

if __name__ == "__main__":
    generate_digit_image()
