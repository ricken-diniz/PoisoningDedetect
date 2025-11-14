from modelNet import Net
from lime import lime_image
import torch
from skimage.segmentation import mark_boundaries
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

model = Net()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

image = np.array(Image.open('mnist_example.png'))
explainer = lime_image.LimeImageExplainer()

explanation = explainer.explain_instance(
    image,
    classifier_fn=model.predict,
    top_labels=1,
    hide_color=0,
    num_samples=1000
)

temp, mask = explanation.get_image_and_mask(
    label=explanation.top_labels[0],
    positive_only=True,
    hide_rest=False,
    num_features=5,
    min_weight=0.1
)

probs = model.predict([image])
pred_class = np.argmax(probs, axis=1)[0]
confidence = probs[0][pred_class]

print(f"Classe prevista: {pred_class} (confiança: {confidence:.2%})")

lime_img = mark_boundaries(temp / 255.0, mask)

# Salva em arquivo
plt.imsave("lime_result.png", lime_img)