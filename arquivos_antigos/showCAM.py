from GradCAM import GradCAM

gradcam_obj = GradCAM(img_path='mnist_example.png',
                        model_path="model.pt",
                        select_t_layer=False)
gradcam_obj()   