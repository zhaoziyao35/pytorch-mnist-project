from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import io
import base64

app = Flask(__name__)
CORS(app)

# ---------- 定义模型（和训练时一致） ----------
class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)#有几个类别改成几；这个是0-9的数字识别

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# ---------- 加载训练好的模型 ----------
model = SimpleNN()
model.load_state_dict(torch.load('mnist_model.pth', map_location='cpu'))#mnist_model.pth模型文件，不同的模型要换
model.eval()  # 切换到推理模式

# ---------- 图片预处理 ----------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),#不同的图片尺寸也可能不同
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))#黑白图片
])
#彩色图片格式不同
# transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        # std=[0.229, 0.224, 0.225]) 


# ---------- 预测接口 ----------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. 接收前端传来的图片（base64 格式）
        data = request.json
        image_data = base64.b64decode(data['image'].split(',')[1])
        image = Image.open(io.BytesIO(image_data))
        
        # 2. 预处理
        image = transform(image).unsqueeze(0)  # 加一个 batch 维度
        
        # 3. 预测
        with torch.no_grad():
            output = model(image)
            predicted = output.argmax().item()#0-9
            probabilities = torch.softmax(output, dim=1).squeeze().tolist()
        #也可以加文字版结果  # 可选：把 0/1 转成文字
    #class_names = ['猫', '狗']
    #predicted_name = class_names[predicted]


        # 4. 返回结果
        return jsonify({
            'prediction': predicted,
            'probabilities': probabilities
            #'prediction_name': predicted_name,    新增文字版结果
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)