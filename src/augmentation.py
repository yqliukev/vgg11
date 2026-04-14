import vgg_11
import torch
import torchvision
import matplotlib.pyplot as plt

if __name__ == "__main__":
    ## create list of augment data
    transform = [
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.RandomHorizontalFlip(p = 1)
        ]),
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.RandomVerticalFlip(p = 1)
        ]),
        # 0.1 Gaussian noise is chosen
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x : x + (0.1 ** 0.5) * torch.randn_like(x))
        ])
    ]

    ## load in augmented training data
    train_data = vgg_11.load_training(transform)
    train_accuracies = []
    ## retrain with augmented data
    for epoch in range(1, vgg_11.epochs + 1):
        train_result = vgg_11.train(epoch, train_data)
        train_accuracies.append(train_result[0])
    torch.save(vgg_11.net.state_dict(), "./model/vgg11aug.pt")
    plt.plot(train_accuracies)
    plt.show()

    ## copying over tests from e2q3
    results = []

    ## part e
    # general case
    test_data = vgg_11.load_testing()
    results.append(vgg_11.test("Base", test_data)[0])

    ## Testing for all generalization tests as in Part 3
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

    ## Plotting
    plt.bar(["Base", "Horizontal Flip", "Vertical Flip"], results[:3])
    plt.show()

    plt.bar(["Base", "0.01", "0.1", "1"], [results[0], results[3], results[4], results[5]])
    plt.show()
    
