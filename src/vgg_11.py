import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import ssl
import matplotlib.pyplot as plt
import numpy as np
ssl._create_default_https_context = ssl._create_unverified_context

## Defining the VGG11 class
class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, 1, 1)
        self.conv1_bn = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, 1, 1)
        self.conv2_bn = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, 3, 1, 1)
        self.conv3_bn = nn.BatchNorm2d(256)

        self.conv4 = nn.Conv2d(256, 256, 3, 1, 1)
        self.conv4_bn = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 512, 3, 1, 1)
        self.conv5_bn = nn.BatchNorm2d(512)

        self.conv6 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv6_bn = nn.BatchNorm2d(512)
        self.conv7 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv7_bn = nn.BatchNorm2d(512)
        self.conv8 = nn.Conv2d(512, 512, 3, 1, 1)
        self.conv8_bn = nn.BatchNorm2d(512)

        self.fc1 = nn.Linear(512, 4096)
        self.drop1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(4096, 4096)
        self.drop2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(4096, 10)

    def forward(self, input):
        c1 = F.max_pool2d(F.relu(self.conv1_bn(self.conv1(input))), (2, 2))
        c2 = F.max_pool2d(F.relu(self.conv2_bn(self.conv2(c1))), (2, 2))
        c3 = F.relu(self.conv3_bn(self.conv3(c2)))
        c4 = F.max_pool2d(F.relu(self.conv4_bn(self.conv4(c3))), (2, 2))
        c5 = F.relu(self.conv5_bn(self.conv5(c4)))
        c6 = F.max_pool2d(F.relu(self.conv6_bn(self.conv6(c5))), (2, 2))
        c7 = F.relu(self.conv7_bn(self.conv7(c6)))
        c8 = F.max_pool2d(F.relu(self.conv8_bn(self.conv8(c7))), (2, 2))

        c8 = torch.flatten(c8, 1)
        f1 = self.drop1(F.relu(self.fc1(c8)))
        f2 = self.drop2(F.relu(self.fc2(f1)))
        output = self.fc3(f2)

        return output

# define net training and testing parameters
net = Net()
criterion = nn.CrossEntropyLoss()
batch_size_train = 32
batch_size_test = 1024
epochs = 5
optimizer = optim.SGD(net.parameters(), lr = 0.01)
log_interval = 10

# load in data
# if transform list is not empty, adds augmented data for each transformation
def load_training(transform = []):
    train_mnist = []
    transform.append(
        torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor()
        ])
    )
    for augment in transform: 
        train_mnist.append(
            torchvision.datasets.MNIST(
                "./data/", 
                train = True,
                download = True,
                transform = augment
            )
        )
    train_mnist = torch.utils.data.ConcatDataset(train_mnist)
    
    train_data = torch.utils.data.DataLoader(train_mnist, batch_size = batch_size_train, shuffle = True)
    return train_data

# load in testing data
# optional attribute for custom transforming data
def load_testing(transform = None):
    if not transform:
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)), 
            torchvision.transforms.ToTensor()
        ])

    test_mnist = torchvision.datasets.MNIST(
        "./data/",
        train = False,
        download = True,
        transform = transform
    )
    test_data = torch.utils.data.DataLoader(test_mnist, batch_size = batch_size_test, shuffle = True)

    return test_data

def train(epoch, train_data):
    net.train()
    train_loss = 0
    correct = 0
    for id, (data, target) in enumerate(train_data):
        # get p
        optimizer.zero_grad()
        output = net(data)
        pred = output.max(1)[1]

        # get accuracy
        correct += pred.eq(target).sum().item()

        # get loss
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        # logging
        if id % log_interval == 0:
            print("Trainig: Epoch: {}, Progress: {} / {}".format(
                epoch, id * len(data), len(train_data.dataset)
            ))
        train_loss += loss.item()
    accuracy = correct / len(train_data.dataset)
    return accuracy, train_loss

def test(epoch, test_data):
    net.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for id, (data, target) in enumerate(test_data):
            # get ouptut
            output = net(data)
            pred = output.max(1)[1]

            # add loss and accuracy
            correct += pred.eq(target).sum().item()
            test_loss += criterion(output, target).item()

            # logging
            if id & log_interval == 0:
                print("Testing: Epoch: {}, Progress {} / {}".format(
                    epoch, id * len(data), len(test_data.dataset)
                ))
    accuracy = correct / len(test_data.dataset)
    return accuracy, test_loss

# Training and testing in one function with plotting over all epochs
def create_model(train_data, test_data, name = "vgg11.pt"):
    # initialize process datasets
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []

    # initial test
    test_result = test(0, test_data)
    test_accuracies.append(test_result[0])
    test_losses.append(test_result[1])

    # running through epochs
    for epoch in range(1, epochs + 1):
        train_result = train(epoch, train_data)
        train_accuracies.append(train_result[0])
        train_losses.append(train_result[1])

        test_result = test(epoch, test_data)
        test_accuracies.append(test_result[0])
        test_losses.append(test_result[1])
    torch.save(net.state_dict(), "./model/" + name)

    # report results
    print("training accuracy:", train_accuracies)
    print("training loss:", train_losses)
    print("test accuracy:", test_accuracies)
    print("test loss:", test_losses)

    # plot results
    plt.plot(np.arange(1, epochs + 1), np.array(train_accuracies), color = "green")
    plt.show()
    plt.plot(np.arange(1, epochs + 1), np.array(train_losses), color = "blue")
    plt.show()
    plt.plot(np.arange(0, epochs + 1), np.array(test_accuracies), color = "red")
    plt.show()
    plt.plot(np.arange(0, epochs + 1), np.array(test_losses), color = "orange")
    plt.show()



#### RUN ONE RESULTS B = 32 ####
# train_accuracies = [0.9609166666666666, 0.9895166666666667, 0.9931666666666666, 0.9948, 0.99635]
# train_losses = [251.08995820500422, 63.99568440418807, 42.567794032700476, 29.82245071530633, 21.31056071724379]
# test_accuracies = [0.098, 0.9851, 0.9904, 0.9943, 0.9945, 0.9916] 
# test_losses = [23.028923749923706, 0.4528083372861147, 0.2770802900195122, 0.19646668434143066, 0.18577197287231684, 0.30107948929071426]

#### RUN TWO RESULTS B = 64 ####
# train_accuracies = [0.95395, 0.99, 0.9945833333333334, 0.99685, 0.9979333333333333]
# train_losses = [162.7827284024097, 30.260555955581367, 17.09701404889347, 9.959405273271841, 6.5282282843618304] 
# test_accuracies = [0.0974, 0.9846, 0.9903, 0.9896, 0.9911, 0.9953]
# test_losses = [23.024001359939575, 0.47510639391839504, 0.27500524651259184, 0.333146532997489, 0.2776898229494691, 0.16652880888432264]
