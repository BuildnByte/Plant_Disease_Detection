import torch
import torch.nn as nn
import torchvision.models as models
import streamlit as st
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.se = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.se(x)

class HybridModel(nn.Module):
    def __init__(self, num_classes=38):
        super(HybridModel, self).__init__()
        resnet = models.resnet50(weights=None)
        self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        densenet = models.densenet121(weights=None)
        self.densenet_backbone = densenet.features
        
        self.se_block = SEBlock(3072)
        
        self.classifier = nn.Sequential(
            nn.Linear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        res_features = self.resnet_backbone(x)
        res_features = nn.functional.adaptive_avg_pool2d(res_features, (1, 1))
        res_features = torch.flatten(res_features, 1)

        dense_features = self.densenet_backbone(x)
        dense_features = nn.functional.adaptive_avg_pool2d(dense_features, (1, 1))
        dense_features = torch.flatten(dense_features, 1)

        combined_features = torch.cat((res_features, dense_features), dim=1)
        combined_features = self.se_block(combined_features)
        
        out = self.classifier(combined_features)
        return out

@st.cache_resource
def load_disease_model():
    model = HybridModel(num_classes=38)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load('best_hybrid_resnet_densenet.pth', map_location=device), strict=False)
    model.to(device)
    model.eval()
    return model, device

@st.cache_resource
def load_hed_model():
    return ort.InferenceSession('hed_leaf_model.onnx')

def extract_leaf(image_file):
    # Load image via PIL
    img = Image.open(image_file).convert('RGB')
    orig_w, orig_h = img.size
    
    # Preprocess for HED
    hed_size = 320
    img_resized = img.resize((hed_size, hed_size), Image.BILINEAR)
    img_array = np.array(img_resized).astype(np.float32) / 255.0
    
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_array = (img_array - mean) / std
    img_array = np.transpose(img_array, (2, 0, 1)) # HWC to CHW
    img_array = np.expand_dims(img_array, axis=0) # Add batch dim
    
    # Run Inference
    ort_sess = load_hed_model()
    input_name = ort_sess.get_inputs()[0].name
    preds = ort_sess.run(None, {input_name: img_array.astype(np.float32)})
    
    # Extract soft mask
    fused = preds[-1][0, 0] # Output shape is (1, 1, 320, 320)
    
    # Post-process mask
    fused_resized = cv2.resize(fused, (orig_w, orig_h))
    binary_mask = (fused_resized > 0.4).astype(np.uint8) * 255
    
    # Find largest contour to focus on main leaf
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    original_img_np = np.array(img)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        leaf_mask = np.zeros_like(binary_mask)
        cv2.drawContours(leaf_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        
        # We want the background to be white
        white_bg = np.ones_like(original_img_np) * 255
        idx = (leaf_mask > 0)
        white_bg[idx] = original_img_np[idx]
        final_img = white_bg
    else:
        final_img = original_img_np
        leaf_mask = binary_mask

    return leaf_mask, final_img

#loading the model
def model_prediction(image_array):
    model, device = load_disease_model()
    # image_array is a numpy array of the isolated leaf image, we need to resize it to 128x128
    image_resized = cv2.resize(image_array, (128, 128))
    
    # Preprocess for PyTorch
    img_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
    # Add batch dimension and move to device
    input_arr = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        prediction = model(input_arr)
        result_index = torch.argmax(prediction, dim=1).item()
        
    return result_index

st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page",["Home","About","Disease Recognition"])

if(app_mode=="Home"):
    st.header("CROP DISEASE DETECTION SYSTEM")
    image_path = "home_page.jpeg"
    st.image(image_path,use_column_width=True,width=50)

if(app_mode=="About"):
    st.header("Just checking if the camera input works")
    camera_input = st.camera_input("Capture Image", key="firstCamera", help="Basic input")
    if camera_input:
        st.image(camera_input)
elif(app_mode=="Disease Recognition"):
    st.header("Disease Recognition")
    test_image = st.file_uploader("Choose an Image:")
    if(st.button("Show Image")):
        st.image(test_image,use_column_width=True)

    #prediction
    if(st.button("Predict") and test_image is not None):
        st.write("Our Prediction")
        
        # Process image to extract leaf
        leaf_mask, final_img = extract_leaf(test_image)
        
        # Show extraction process
        col1, col2 = st.columns(2)
        with col1:
            st.image(leaf_mask, caption="Detected Edge Mask", use_column_width=True)
        with col2:
            st.image(final_img, caption="Isolated Leaf", use_column_width=True)
            
        result_index = model_prediction(final_img)
        #define class
        class_name = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
        solutions = {
            'Apple___Apple_scab' : 'Apple scab prevention: \n1) Choose resistant varieties. \n2) Clean up leaf litter. \n3) Prune strategically. \n4) Use fungicides. \n5) Consider beneficial organisms.🍎🌿',
            'Apple__Black_rot' : 'To prevent black rot in apples: \n1) Prune: Remove infected parts. \n2) Baking Soda Spray: Use a mixture of baking soda and water as a fungicide. \n3) Clean Up: Clear debris around trees. \n4) Keep Plants Dry: Use fans for airflow. 🍎',
            'Apple___Cedar_apple_rust' : 'To prevent cedar apple rust: \n1) Choose a distant planting site. \n2) Remove nearby cedar trees. \n3) Prune affected branches. \n4) Plant disease-resistant cultivars. 🍎🌿',
            'Apple___healthy' : 'Ah your apple is one of the freshest I have seen!😊',
            'Blueberry__healthy' : 'Ah your blueberry is one of the freshest I have seen!😊',
            'Cherry_(including_sour)___Powdery_mildew' : 'To prevent powdery mildew in cherry trees: \n1) Space plantings, prune for air circulation. \n2) Avoid excess nitrogen fertilizer. 🍒🌿',
            'Cherry_(including_sour)___healthy' : 'Ah your cherry is one of the freshest I have seen!😊',
            'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot' : 'To prevent gray leaf spot in corn: \n1) Use resistant hybrids. \n2) Rotate crops. \n3) Manage residue. \n4) Consider fungicides. 🌽🍃',
            'Corn_(maize)___Common_rust_' : 'To prevent common rust in corn: \n1) resistant hybrids. \n2) scouting. \n3) strategic fungicides. 🌽🌾',
            'Corn_(maize)___Northern_Leaf_Blight' : 'To prevent Northern Corn Leaf Blight (NCLB) in corn: \n1) Choose resistant hybrids. \n2) Rotate crops. \n3) Manage residue. \n4) Consider fungicides. 🌽🌾',
            'Corn_(maize)___healthy' : 'Ah your corn is one of the freshest I have seen!😊',    
            'Grape___Black_rot' : 'To prevent grape black rot: \n1) Prune for air circulation. \n2) Remove infected plant material. \n3) Consider early fungicide sprays. 🍇🌿',
            'Grape___Esca_(Black_Measles)' : 'To prevent black measles (also known as esca) in grapevines: \n1) Good Sanitation: Remove infected plant material promptly. \n2) Prune for Air Circulation: Keep the vine canopy open. \n3) Consider Lime Sulfur Sprays: They can manage the pathogens causing black measles. 🍇🌿',
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)' : 'To prevent leaf blight in grapevines: \n1) Good Sanitation: Remove infected plant material promptly. \n2) Prune for Air Circulation: Keep the vine canopy open. \n3) Consider Lime Sulfur Sprays: They can manage the pathogens causing black measles. 🍇🌿',
            'Grape___healthy' : 'Ah your grapes is one of the freshest I have seen!😊',
            'Orange___Haunglongbing_(Citrus_greening)' : 'To prevent citrus greening in oranges: \n1) Control Asian Citrus Psyllid. \n2) Use Certified Citrus Plants. \n3) Apply trace amounts of nutrients to leaves or roots🍊🌿',
            'Peach___Bacterial_spot' : 'To prevent bacterial spots in peaches: \n1) Plant resistant varieties. \n2) Rotate your crops. \n3) Clean up plant debris. \n4) Regularly prune and stake🍑🌿',
            'Peach___healthy' : 'Ah your peach is one of the freshest I have seen!😊',
            'Pepper,_bell___Bacterial_spot' : 'To prevent bacterial spots in bell peppers: \n1) Choose resilient varieties. \n2) Start with clean seeds. \n3) Rotate your crops. \n4) Clean up all plant debris 🌶🌿',
            'Pepper,_bell___healthy' : 'Ah your bell pepper is one of the freshest I have seen!😊',
            'Potato___Early_blight' : 'To prevent early blight in potatoes: \n1) Crop Rotation. \n2) Fertility Balance. \n3) Pile soil around potatoes as they grow. \n4) Weed Control 🥔🌿',
            'Potato___Late_blight' : 'To prevent late blight in potatoes: \n1) Plant healthy, certified seed potato tubers. \n2) Cleanup Cull Piles. \n3) Apply fungicides preventively. \n4) Maintain proper air drainage 🥔🌿',
            'Potato___healthy' : 'Ah your potato is one of the freshest I have seen!😊',
            'Raspberry___healthy' : 'Ah your raspberry is one of the freshest I have seen!😊',
            'Soybean___healthy' : 'Ah your soybean is one of the freshest I have seen!😊',
            'Squash___Powdery_mildew' : 'To prevent powdery mildew in squash: \n1) Plant resistant varieties. \n2) Ensure proper air flow. \n3) Add compost to the soil. \n4) Cleanup fallen leaves and soil debris 🌿',
            'Strawberry___Leaf_scorch' : 'To prevent leaf scorch in strawberries: \n1) Choose a sunny, breezy spot. \n2) evaluate resistant cultivars. \n3) frequent transplants 🍓🌿',                                  
            'Strawberry___healthy' : 'Ah your strawberries is one of the freshest I have seen!😊',            
            'Tomato___Bacterial_spot' : 'To prevent bacterial spots in tomatoes: \n1) Plant certified disease-free seeds. \n2) sterilize the soil medium. \n3) avoid sprinler showers. \n4) remove any symptomatic leaves 🍅🌿',
            'Tomato___Early_blight' : 'To prevent early blight in tomatoes: \n1) Rotate planting areas anually. \n2) follow the deep planting method. \n3) prune low 🍅🌿',
            'Tomato___Late_blight' : 'To prevent late blight in tomatoes: \n1) Plant resistant varieties. \n2) give proper spacing to tomatoes. \n3) spray organic fungicides preventively 🍅🌿',
            'Tomato___Leaf_Mold' : 'To prevent leaf mold in tomatoes: \n1) Choose a sunny, breezy spot. \n2) evaluate resistant cultivars. \n3) ensure adequate spacing to allow for good airflow 🍅🌿',
            'Tomato___Septoria_leaf_spot' : 'To prevent Septoria Leaf Spot in tomatoes: \n1) Maintain garden hygiene. \n2) promote airflow. \n3) use correct watering methods. \n4) choose strong varieties 🍅🌿',
            'Tomato___Spider_mites Two-spotted_spider_mite' : 'To prevent Two-Spotted Spider Mites: \n1) Regularly hydrate tomatoes. \n2) maintain garden hygiene. \n3) use a natural insecticide or spray 🍅🌿',
            'Tomato___Target_Spot' : 'To prevent target spots in tomatoes: \n1) Stake the tomatoes. \n2) water them early in the morning, water at the base of the plant 🍅🌿',
            'Tomato___Tomato_Yellow_Leaf_Curl_Virus' : 'To prevent Yellow Leaf Curl Virus in tomatoes: \n1) Choose resilient tomato varieties. \n2) avoid viral hotspots. \n3) do regular crop rotation 🍅🌿',
            'Tomato___Tomato_mosaic_virus' : 'To prevent Mosaic Virus in tomatoes: \n1) Plant resistant varieties. \n2) avoid viral hotspots. \n3) maintain regular crop rotation 🍅🌿',
            'Tomato___healthy' : 'Ah your tomato is one of the freshest I have seen!😊'
        }
        st.success("Model is predicting it's a {}".format(class_name[result_index]))
        st.success("{}".format(solutions[class_name[result_index]]))

