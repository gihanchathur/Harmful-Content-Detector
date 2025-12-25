from PIL import Image, ImageDraw, ImageFont
import os
import json

sinhala_letters = [
    'අ', 'ආ', 'ඇ', 'ඈ', 'ඉ', 'ඊ', 'උ', 'ඌ', 'ඍ', 'ඎ', 
    'එ', 'ඒ', 'ඓ', 'ඔ', 'ඕ', 'ඖ',
    'ක', 'ඛ', 'ග', 'ඝ', 'ඞ', 'ඟ', 'ච', 'ඡ', 'ජ', 'ඣ', 'ඤ',
    'ට', 'ඨ', 'ඩ', 'ඪ', 'ණ', 'ඬ', 'ත', 'ථ', 'ද', 'ධ', 'න',
    'ප', 'ඵ', 'බ', 'භ', 'ම', 'ය', 'ර', 'ල', 'ව', 'ශ', 'ෂ', 'ස', 'හ', 'ළ', 'ෆ'
]

output_folder = 'sinhala_dataset'
img_size = (64, 64)
font_size = 48
background_color = 'white'
text_color = 'black'
script_dir = os.path.dirname(os.path.abspath(__file__))

folder_path = os.path.join(script_dir, 'fonts_few')
installed_fonts = os.listdir(folder_path)

def generate_dataset():
    os.makedirs(output_folder, exist_ok=True)
    labels = {}
            
    for font_name in installed_fonts:
        font_path = os.path.join(script_dir, 'fonts_few', font_name)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except IOError:
            print(f"⚠️ Font '{font_path}' could not be loaded. Skipping...")
            continue
            
        font_clean = os.path.splitext(os.path.basename(font_name))[0].replace(' ', '_')
        for char in sinhala_letters:
            img = Image.new('RGB', img_size, background_color)
            draw = ImageDraw.Draw(img)
            center_x = img_size[0] // 2
            center_y = img_size[1] // 2
            draw.text((center_x, center_y), char, fill=text_color, font=font, anchor="mm")
            filename = f"{font_clean}_{ord(char)}.png"
            img.save(os.path.join(output_folder, filename))
            labels[filename] = char

    # Save labels
    with open(os.path.join(output_folder, 'labels.json'), 'w', encoding='utf-8') as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Dataset generated: {len(labels)} images created in '{output_folder}'")

if __name__ == "__main__":
    generate_dataset()





