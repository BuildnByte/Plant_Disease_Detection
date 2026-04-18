import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import streamlit as st
import numpy as np

#loading the model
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

def model_prediction(test_image):
    model, device = load_disease_model()
    
    image = Image.open(test_image).convert('RGB')
    image = image.resize((128, 128))
    image_array = np.array(image)
    
    img_tensor = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255.0
    input_arr = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        prediction = model(input_arr)
        result_index = torch.argmax(prediction, dim=1).item()
        
    return result_index

st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page",["Home","About","Disease Recognition"])

if(app_mode=="Home"):
    st.header("CROP DISEASE DETECTION SYSTEM")
    image_path = r"C:\Users\aryan\OneDrive\Desktop\home_page.jpeg"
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
    if(st.button("Predict")):
        st.write("Our Prediction")
        result_index = model_prediction(test_image)
        #define class
        class_name = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
        st.success("Model is predicting it's a {}".format(class_name[result_index]))



