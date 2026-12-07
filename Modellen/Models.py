import torch
from torch import nn #<--- Fordi jeg ik vil skrive torch.nn.Module hver gang
from torch.nn import AdaptiveAvgPool2d


#Model struktur inspireret fra https://www.learnpytorch.io/
# input_shape: 256*256
#



#---------------------------- Pre Conv Modeller (1) -----------------------------------#
class GraveXModelV1_1(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=output_shape),
        )

    def forward(self, x):
        return self.layer_stack(x)


class GraveXModelV1_2(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
        )

    def forward(self, x):
        return self.layer_stack(x)

class GraveXModelV1_3(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
        )

    def forward(self, x):
        return self.layer_stack(x)



#--------------------------- Flere Conv Blocks (2) -----------------------------------------------------#
def simple_conv_layer(input_shape: int, hidden_units: int):
    return nn.Sequential(
        nn.Conv2d(in_channels=input_shape, out_channels=hidden_units, kernel_size=3, padding=1),
        nn.ReLU()
    )


#--------------------------- Stage 2: filters x pooling -----------------------------------------------#
class GraveXModelV2_NoPool(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            simple_conv_layer(input_shape=input_shape, hidden_units=hidden_units),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 28 * 28, out_features=output_shape),
        )

    def forward(self, x: torch.Tensor):
        x = self.conv_block(x)
        x = self.classifier(x)
        return x


class GraveXModelV2_Pool(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            simple_conv_layer(input_shape=input_shape, hidden_units=hidden_units),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 14 * 14, out_features=output_shape)
        )

    def forward(self, x: torch.Tensor):
        x = self.conv_block(x)
        x = self.classifier(x)
        return x

for h in [4, 8, 16, 32, 64]:
    GraveXModelV2_NoPool(1, h, 10)
    GraveXModelV2_Pool(1, h, 10)




#---------------------- Dybere Model ------------------------#
def conv_layer(input_shape: int, output_shape: int):
    return nn.Sequential(
        nn.Conv2d(input_shape, output_shape, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(output_shape, output_shape, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )

class GraveXModelV3_1(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            conv_layer(input_shape, hidden_units),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units * 14 * 14, output_shape)    # 28 -> 14
        )

    def forward(self, x):
        return self.classifier(self.layer_stack(x))


class GraveXModelV3_2(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            conv_layer(input_shape, hidden_units),
            conv_layer(hidden_units, hidden_units*2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units*2 * 7 * 7, output_shape)    # 28 -> 14 -> 7
        )

    def forward(self, x):
        return self.classifier(self.layer_stack(x))


class GraveXModelV3_3(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            conv_layer(input_shape, hidden_units),
            conv_layer(hidden_units, hidden_units*2),
            conv_layer(hidden_units*2, hidden_units*4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units*4 * 3 * 3, output_shape)    # 7 -> 3
        )

    def forward(self, x):
        return self.classifier(self.layer_stack(x))


class GraveXModelV3_4(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            conv_layer(input_shape, hidden_units),
            conv_layer(hidden_units, hidden_units*2),
            conv_layer(hidden_units*2, hidden_units*4),
            conv_layer(hidden_units*4, hidden_units*8),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            #nn.Dropout(p=dropout) #SKal prøves med og uden dropout for stage 4!
            nn.Linear(hidden_units*8 * 1 * 1, output_shape)    # 3 -> 1
        )

    def forward(self, x):
        return self.classifier(self.layer_stack(x))



#-----------------Tilføjelse af [BatchNorm, Dropout, WeightDecay]------------------#
def conv_layer_BN(input_shape: int, output_shape: int):
    return nn.Sequential(
        nn.Conv2d(input_shape, output_shape, 3, padding=1),
        nn.BatchNorm2d(output_shape),
        nn.ReLU(),
        nn.Conv2d(output_shape, output_shape, 3, padding=1),
        nn.BatchNorm2d(output_shape),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )

class GraveXModelV4_BN(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            conv_layer_BN(input_shape, hidden_units),
            conv_layer_BN(hidden_units, hidden_units*2),
            conv_layer_BN(hidden_units*2, hidden_units*4),
            conv_layer_BN(hidden_units*4, hidden_units*8),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            #nn.Dropout(p=dropout) #Prøv med og uden dropout!!!
            nn.Linear(hidden_units*8 * 1 * 1, output_shape)    # 3 -> 1
        )

    def forward(self, x):
        return self.classifier(self.layer_stack(x))


######
#Weight_decay ændres i main filen med fx optimizer = optim.SGD(model.parameters(), lr=0.001, weight_decay=decay)
#Skal nok prøves med både AdamW og SGD
######


# ---------------- NYT: det der manglede til V4 ----------------

def sep_conv(in_ch: int, out_ch: int):
    # Trin 1 (depthwise): hver kanal får sit eget 3x3 filter
    # Trin 2 (pointwise): 1x1 conv blander kanalerne sammen
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU(),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
    )

def depthwise_separable_conv(input_shape: int, output_shape: int):
    # Samme opbygning som conv_layer, bare med depthwise + pointwise
    return nn.Sequential(
        sep_conv(input_shape, output_shape),
        sep_conv(output_shape, output_shape),
        nn.MaxPool2d(2)
    )



class GraveXModelV_DSC(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int, dropout: float = 0.3):
        super().__init__()
        self.layer_stack = nn.Sequential(
            depthwise_separable_conv(input_shape, hidden_units),
            depthwise_separable_conv(hidden_units, hidden_units * 2),
            depthwise_separable_conv(hidden_units * 2, hidden_units * 4),
            depthwise_separable_conv(hidden_units * 4, hidden_units * 8)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Dropout(p=dropout),   # NYT: dropout
            nn.Linear(hidden_units * 8 * 4 * 4, output_shape)
        )

    def forward(self, x):
        x = self.layer_stack(x)
        x = self.classifier(x)
        return x

