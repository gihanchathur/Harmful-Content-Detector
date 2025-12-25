import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from PIL import Image
from sklearn.model_selection import train_test_split

# Configuration
file_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(file_dir, "archive","SinhalaOCR")
IMAGE_HEIGHT = 32
BATCH_SIZE = 32
EPOCHS = 50
DETECTION_INPUT_SHAPE = (512, 512, 3)
RECOGNITION_INPUT_SHAPE = (IMAGE_HEIGHT, None, 1)

# Load dataset function remains the same
def load_dataset(dataset_path):
    images_dir = os.path.join(dataset_path, "images")
    masks_dir = os.path.join(dataset_path, "masks")
    labels_path = os.path.join(dataset_path, "labels.json")
    
    with open(labels_path, "r", encoding="utf-8") as f:
        labels_data = json.load(f)
    
    data = []
    char_set = set()
    
    for item in labels_data:
        for uuid, annotations in item.items():
            image_path = os.path.join(images_dir, f"image_{uuid}.png")
            mask_path = os.path.join(masks_dir, f"mask_{uuid}.png")
            
            if not (os.path.exists(image_path) and os.path.exists(mask_path)):
                continue
                
            words = []
            for ann in annotations:
                words.append(ann["text"])
                char_set.update(list(ann["text"]))
            
            data.append({
                "uuid": uuid,
                "image_path": image_path,
                "mask_path": mask_path,
                "annotations": annotations,
                "text": " ".join(words)
            })
    
    char_list = sorted(list(char_set))
    char_to_num = {char: idx+1 for idx, char in enumerate(char_list)}
    num_to_char = {idx+1: char for idx, char in enumerate(char_list)}
    
    return data, char_to_num, num_to_char, char_list

# Fixed CTC Layer
class CTCLayer(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loss_fn = tf.keras.backend.ctc_batch_cost

    def call(self, inputs):
        y_true, y_pred, input_length, label_length = inputs
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        return loss

# Fixed data generator
def recognition_data_generator(data, char_to_num, batch_size=BATCH_SIZE):
    while True:
        batch_indices = np.random.choice(len(data), batch_size)
        batch_images = []
        batch_labels = []
        input_length = []
        label_length = []
        
        max_width = 0
        
        for idx in batch_indices:
            item = data[idx]
            img = Image.open(item["image_path"]).convert("L")
            img = np.array(img)
            
            for ann in item["annotations"]:
                x, y, w, h = ann["x"], ann["y"], ann["width"], ann["height"]
                word_img = img[y:y+h, x:x+w]
                
                ratio = IMAGE_HEIGHT / h
                new_width = int(w * ratio)
                resized = np.array(Image.fromarray(word_img).resize((new_width, IMAGE_HEIGHT)))
                
                resized = resized.astype(np.float32) / 255.0
                resized = np.expand_dims(resized, axis=-1)
                
                batch_images.append(resized)
                
                text = ann["text"]
                encoded = [char_to_num[c] for c in text]
                batch_labels.append(encoded)
                label_length.append(len(encoded))
                input_length.append(new_width // 4)
                
                if new_width > max_width:
                    max_width = new_width
        
        # Pad images
        padded_images = np.zeros((len(batch_images), IMAGE_HEIGHT, max_width, 1))
        for i, img in enumerate(batch_images):
            padded_images[i, :, :img.shape[1], :] = img
        
        # Pad labels
        max_label_len = max(len(label) for label in batch_labels)
        padded_labels = np.zeros((len(batch_labels), max_label_len))
        for i, label in enumerate(batch_labels):
            padded_labels[i, :len(label)] = label
        
        # Convert to correct shapes
        input_length = np.array(input_length)[:, np.newaxis]  # Shape: (batch_size, 1)
        label_length = np.array(label_length)[:, np.newaxis]  # Shape: (batch_size, 1)
        
        # Prepare inputs dictionary
        inputs = {
            'input': padded_images,
            'labels': padded_labels,
            'input_length': input_length,
            'label_length': label_length
        }
        
        # Dummy output (zeros with shape (batch_size, 1))
        outputs = np.zeros((len(batch_images), 1))
        
        yield inputs, outputs

# Fixed CRNN Model
def build_crnn_model(num_chars, input_shape=RECOGNITION_INPUT_SHAPE):
    # Input layers
    input_img = layers.Input(shape=input_shape, name='input')
    labels = layers.Input(name='labels', shape=[None], dtype='int32')
    input_length = layers.Input(name='input_length', shape=[1], dtype='int32')
    label_length = layers.Input(name='label_length', shape=[1], dtype='int32')
    
    # CNN Feature Extraction
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((1,2))(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((1,2))(x)
    
    # Prepare for RNN
    x = layers.Permute((2, 1, 3))(x)
    x = layers.Reshape((-1, 512))(x)
    x = layers.Dense(64, activation='relu')(x)
    
    # RNN layers
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    
    # Output layer
    y_pred = layers.Dense(num_chars + 1, activation='softmax', name='y_pred')(x)
    
    # CTC Loss Layer (using list input)
    ctc_loss = CTCLayer(name='ctc_loss')([labels, y_pred, input_length, label_length])
    
    model = Model(
        inputs=[input_img, labels, input_length, label_length],
        outputs=ctc_loss
    )
    
    return model

# Text detection model remains the same
def build_detection_model(input_shape=DETECTION_INPUT_SHAPE):
    model = tf.keras.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(256, (3,3), activation='relu', padding='same'),
        layers.UpSampling2D((2,2)),
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.UpSampling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.UpSampling2D((2,2)),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.Conv2D(1, (1,1), activation='sigmoid')
    ])
    return model

# Main training function
def train_ocr(dataset_path=DATASET_PATH):
    print("Loading dataset...")
    data, char_to_num, num_to_char, char_list = load_dataset(dataset_path)
    print("Dataset loaded successfully.")
    train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)
    
    print(f"Loaded {len(data)} samples")
    print(f"Character set: {'  '.join(char_list)}")
    
    # Build and compile models
    print("Building the model...")
    detection_model = build_detection_model()
    print("model building complete")
    print("Compiling the model...")
    detection_model.compile(optimizer='adam', loss='binary_crossentropy')
    print("Detection model compiled successfully.")
    recognition_model = build_crnn_model(len(char_list))
    recognition_model.compile(
        optimizer='adam',
        loss={'ctc_loss': lambda y_true, y_pred: y_pred}
    )
    
    # Create data generators
    train_gen = recognition_data_generator(train_data, char_to_num)
    val_gen = recognition_data_generator(val_data, char_to_num)
    
    # Train recognition model
    print("Training the recognition model...")
    recognition_model.fit(
        train_gen,
        steps_per_epoch=len(train_data) // BATCH_SIZE,
        validation_data=val_gen,
        validation_steps=len(val_data) // BATCH_SIZE,
        epochs=EPOCHS
    )
    print("Recognition model trained successfully.")
    # Save models
    recognition_model.save("sinhala_ocr_recognition.h5")
    detection_model.save("sinhala_ocr_detection.h5")
    
    print("Training completed. Models saved.")

if __name__ == "__main__":
    train_ocr()
    
    


# import os
# import json
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras import layers, Model
# from PIL import Image
# from sklearn.model_selection import train_test_split

# # Configuration
# file_dir = os.path.dirname(os.path.abspath(__file__))
# DATASET_PATH = os.path.join(file_dir, "archive","SinhalaOCR")
# IMAGE_HEIGHT = 32  # Fixed height for recognition model
# BATCH_SIZE = 32
# EPOCHS = 50
# DETECTION_INPUT_SHAPE = (512, 512, 3)
# RECOGNITION_INPUT_SHAPE = (IMAGE_HEIGHT, None, 1)


# # Load and process dataset
# def load_dataset(dataset_path):
#     images_dir = os.path.join(dataset_path, "images")
#     masks_dir = os.path.join(dataset_path, "masks")
#     labels_path = os.path.join(dataset_path, "labels.json")
    
#     with open(labels_path, "r", encoding="utf-8") as f:
#         labels_data = json.load(f)
    
#     data = []
#     char_set = set()
    
#     for item in labels_data:
#         for uuid, annotations in item.items():
#             image_path = os.path.join(images_dir, f"image_{uuid}.png")
#             mask_path = os.path.join(masks_dir, f"mask_{uuid}.png")
            
#             if not (os.path.exists(image_path) and os.path.exists(mask_path)):
#                 continue
                
#             words = []
#             for ann in annotations:
#                 words.append(ann["text"])
#                 char_set.update(list(ann["text"]))
            
#             data.append({
#                 "uuid": uuid,
#                 "image_path": image_path,
#                 "mask_path": mask_path,
#                 "annotations": annotations,
#                 "text": " ".join(words)
#             })
    
#     # Create character mapping
#     char_list = sorted(list(char_set))
#     char_to_num = {char: idx+1 for idx, char in enumerate(char_list)}
#     num_to_char = {idx+1: char for idx, char in enumerate(char_list)}
    
#     return data, char_to_num, num_to_char, char_list

# # Data generator for text recognition
# def recognition_data_generator(data, char_to_num, batch_size=BATCH_SIZE):
#     while True:
#         batch_indices = np.random.choice(len(data), batch_size)
#         batch_images = []
#         batch_labels = []
#         input_length = []
#         label_length = []
        
#         max_width = 0
        
#         for idx in batch_indices:
#             item = data[idx]
#             img = Image.open(item["image_path"]).convert("L")  # Grayscale
#             img = np.array(img)
            
#             # Process each word in the image
#             for ann in item["annotations"]:
#                 x, y, w, h = ann["x"], ann["y"], ann["width"], ann["height"]
#                 word_img = img[y:y+h, x:x+w]
                
#                 # Resize to fixed height while maintaining aspect ratio
#                 ratio = IMAGE_HEIGHT / h
#                 new_width = int(w * ratio)
#                 resized = np.array(Image.fromarray(word_img).resize((new_width, IMAGE_HEIGHT)))
                
#                 # Normalize
#                 resized = resized.astype(np.float32) / 255.0
#                 resized = np.expand_dims(resized, axis=-1)
                
#                 batch_images.append(resized)
                
#                 # Encode text
#                 text = ann["text"]
#                 encoded = [char_to_num[c] for c in text]
#                 batch_labels.append(encoded)
#                 label_length.append(len(encoded))
                
#                 # For CTC: input length must be <= width after CNN reduction
#                 input_length.append(new_width // 4)  # Approximate reduction factor
                
#                 if new_width > max_width:
#                     max_width = new_width
        
#         # Pad images to max width in batch
#         padded_images = np.zeros((len(batch_images), IMAGE_HEIGHT, max_width, 1))
#         for i, img in enumerate(batch_images):
#             padded_images[i, :, :img.shape[1], :] = img
        
#         # Pad labels
#         max_label_len = max(len(label) for label in batch_labels)
#         padded_labels = np.zeros((len(batch_labels), max_label_len))
#         for i, label in enumerate(batch_labels):
#             padded_labels[i, :len(label)] = label
        
#         # CTC inputs
#         inputs = {
#             'input': padded_images,
#             'labels': padded_labels,
#             'input_length': np.array(input_length),
#             'label_length': np.array(label_length)
#         }
        
#         # Dummy output for CTC loss
#         outputs = np.zeros(len(batch_images))
        
#         yield inputs, outputs

# # CRNN Model for text recognition
# def build_crnn_model(num_chars, input_shape=RECOGNITION_INPUT_SHAPE):
#     # Input layers
#     input_img = layers.Input(shape=input_shape, name='input')
#     labels = layers.Input(name='labels', shape=[None], dtype='int32')
#     input_length = layers.Input(name='input_length', shape=[1], dtype='int32')
#     label_length = layers.Input(name='label_length', shape=[1], dtype='int32')
    
#     # CNN Feature Extraction
#     x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(input_img)
#     x = layers.MaxPooling2D((2,2))(x)
#     x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
#     x = layers.MaxPooling2D((2,2))(x)
#     x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
#     x = layers.BatchNormalization()(x)
#     x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
#     x = layers.MaxPooling2D((1,2))(x)
#     x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
#     x = layers.BatchNormalization()(x)
#     x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
#     x = layers.MaxPooling2D((1,2))(x)
    
#     # Prepare for RNN
#     x = layers.Permute((2, 1, 3))(x)
#     x = layers.Reshape((-1, 512))(x)
#     x = layers.Dense(64, activation='relu')(x)
    
#     # RNN layers
#     x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
#     x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    
#     # Output layer
#     x = layers.Dense(num_chars + 1, activation='softmax')(x)
    
#     # CTC Loss
#     output = CTCLayer()(labels, x, input_length, label_length)
    
#     model = Model(
#         inputs=[input_img, labels, input_length, label_length],
#         outputs=output
#     )
    
#     # Compile without optimizer/loss since we're using custom loss
#     return model

# # Custom CTC Loss Layer
# class CTCLayer(layers.Layer):
#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         self.loss_fn = tf.keras.backend.ctc_batch_cost

#     def call(self, y_true, y_pred, input_length, label_length):
#         loss = self.loss_fn(y_true, y_pred, input_length, label_length)
#         self.add_loss(loss)
#         return y_pred

# # Text detection model (using mask)
# def build_detection_model(input_shape=DETECTION_INPUT_SHAPE):
#     model = tf.keras.Sequential([
#         # Encoder
#         layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
#         layers.MaxPooling2D((2,2)),
#         layers.Conv2D(64, (3,3), activation='relu', padding='same'),
#         layers.MaxPooling2D((2,2)),
#         layers.Conv2D(128, (3,3), activation='relu', padding='same'),
#         layers.MaxPooling2D((2,2)),
#         layers.Conv2D(256, (3,3), activation='relu', padding='same'),
        
#         # Decoder
#         layers.UpSampling2D((2,2)),
#         layers.Conv2D(128, (3,3), activation='relu', padding='same'),
#         layers.UpSampling2D((2,2)),
#         layers.Conv2D(64, (3,3), activation='relu', padding='same'),
#         layers.UpSampling2D((2,2)),
#         layers.Conv2D(32, (3,3), activation='relu', padding='same'),
#         layers.Conv2D(1, (1,1), activation='sigmoid')
#     ])
#     return model

# # Main training function
# def train_ocr(dataset_path=DATASET_PATH):
#     # Load dataset
#     data, char_to_num, num_to_char, char_list = load_dataset(dataset_path)
#     train_data, val_data = train_test_split(data, test_size=0.2, random_state=42)
    
#     print(f"Loaded {len(data)} samples")
#     print(f"Character set: {''.join(char_list)}")
    
#     # Build and compile detection model
#     detection_model = build_detection_model()
#     detection_model.compile(optimizer='adam', loss='binary_crossentropy')
    
#     # Build and compile recognition model
#     recognition_model = build_crnn_model(len(char_list))
#     recognition_model.compile(optimizer='adam')
    
#     # Create data generators
#     train_gen = recognition_data_generator(train_data, char_to_num)
#     val_gen = recognition_data_generator(val_data, char_to_num)
    
#     # Train recognition model
#     recognition_model.fit(
#         train_gen,
#         steps_per_epoch=len(train_data) // BATCH_SIZE,
#         validation_data=val_gen,
#         validation_steps=len(val_data) // BATCH_SIZE,
#         epochs=EPOCHS
#     )
    
#     # For detection model, you'd need to:
#     # 1. Create a data generator that loads images and masks
#     # 2. Resize images to DETECTION_INPUT_SHAPE
#     # 3. Train detection model
    
#     # Save models
#     recognition_model.save("sinhala_ocr_recognition.h5")
#     detection_model.save("sinhala_ocr_detection.h5")
    
#     print("Training completed. Models saved.")

# if __name__ == "__main__":
#     train_ocr()