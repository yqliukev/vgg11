import vgg_11
import torch
import torchvision
import matplotlib.pyplot as plt

if __name__ == "__main__":
    vgg_11.net.load_state_dict(torch.load("./model/vgg11.pt", weights_only = True))
    results = []

    ## part e
    # general case
    test_data = vgg_11.load_testing()
    results.append(vgg_11.test("Base", test_data)[0])

    # Horizontal Flip
    test_data = vgg_11.load_testing(
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.RandomHorizontalFlip(p = 1)
        ])
    )
    results.append(vgg_11.test("Horizontal Flip", test_data)[0])

    # Vertical Flip
    test_data = vgg_11.load_testing(
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.RandomVerticalFlip(p = 1)
        ])
    )
    results.append(vgg_11.test("Vertical Flip", test_data)[0])

    # 0.01 Noise
    test_data = vgg_11.load_testing(
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x : x + 0.1 * torch.randn_like(x))
        ])
    )
    results.append(vgg_11.test("0.01 Noise", test_data)[0])

    # 0.1 Noise
    test_data = vgg_11.load_testing(
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x : x + (0.1 ** 0.5) * torch.randn_like(x))
        ])
    )
    results.append(vgg_11.test("0.1 Noise", test_data)[0])

    # 1 Noise
    test_data = vgg_11.load_testing(
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x : x + torch.randn_like(x))
        ])
    )
    results.append(vgg_11.test("1 Noise", test_data)[0])


    plt.bar(["Base", "Horizontal Flip", "Vertical Flip"], results[:3])
    plt.show()

    plt.bar(["Base", "0.01", "0.1", "1"], [results[0], results[3], results[4], results[5]])
    plt.show()
    