import torch
from torchvision.models import vgg16_bn, vgg19_bn
from torch import nn
import numpy as np
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

class backbone(nn.Module):
  def __init__(self):
    super().__init__()
    a=vgg16_bn(weights='DEFAULT')
    features=list(a.features.children())
    # Wrapped in nn.ModuleList so that these submodules are correctly registered and moved to CUDA
    self.layers=nn.ModuleList([nn.Sequential(*features[:13]),
                                nn.Sequential(*features[13:23]),
                                nn.Sequential(*features[23:33]),
                                nn.Sequential(*features[33:43])])



  def forward(self, input):
    out=[]
    for layer in self.layers:
      input=layer(input)
      out.append(input)
    return out #result in multiple layers

class PointRegression(nn.Module):
  def __init__(self, inputDim, outDim=8, numFeatures=256):
    super(PointRegression, self).__init__()


    self.conv1=nn.Conv2d(inputDim, numFeatures, kernel_size=3, padding=1)
    self.act1=nn.ReLU()

    self.conv2=nn.Conv2d(numFeatures, numFeatures, kernel_size=3, padding=1)
    self.act2=nn.ReLU()

    self.conv3=nn.Conv2d(numFeatures, numFeatures, kernel_size=3, padding=1)
    self.act3=nn.ReLU()

    self.conv4=nn.Conv2d(numFeatures, numFeatures, kernel_size=3, padding=1)
    self.act4=nn.ReLU()

    self.reg=nn.Conv2d(numFeatures, outDim, kernel_size=3, padding=1)

  def forward(self, input):
    out=self.conv1(input)
    out=self.act1(out)

    out=self.conv2(out)
    out=self.act2(out)

    #out=self.conv3(out)
    #out=self.act3(out)

    #out=self.conv4(out)
    #out=self.act4(out)

    out=self.reg(out)

    out = out.permute(0, 2, 3, 1) #moving channels to the end

    return out.contiguous().view(out.shape[0], -1, 2)

class ConfidenceClassification(nn.Module):
  def __init__(self, inputDim, outDim=320, numFeatures=256):
    super(ConfidenceClassification, self).__init__()
    self.outDim = outDim

    self.conv1=nn.Conv2d(inputDim, numFeatures, kernel_size=3, padding=1)
    self.act1=nn.ReLU()

    self.conv2=nn.Conv2d(numFeatures, numFeatures, kernel_size=3, padding=1)
    self.act2=nn.ReLU()

    self.conv3=nn.Conv2d(numFeatures, numFeatures, kernel_size=3, padding=1)
    self.act3=nn.ReLU()

    self.conv4=nn.Conv2d(numFeatures, numFeatures, kernel_size=3, padding=1)
    self.act4=nn.ReLU()

    self.conv4=nn.Conv2d(numFeatures, 8, kernel_size=3, padding=1) #out from points

  def forward(self, input):
    out=self.conv1(input)
    out=self.act1(out)

    out=self.conv2(out)
    out=self.act2(out)

    #out=self.conv3(out)
    #out=self.act3(out)

    #out=self.conv4(out)
    #out=self.act4(out)

    out=self.conv4(out)

    out = out.permute(0, 2, 3, 1) #moving channels to the end

    return out.contiguous().view(input.shape[0], -1, 2) #transform into pair of background and foregroud confidence



    #return out
    #return self.out(out)

class Decoder(nn.Module):
  def __init__(self, C3_size, C4_size, C5_size, feature_size=256):
    super(Decoder, self).__init__()

    # upsample C5 to get P5 from the FPN paper
    self.P5_1 = nn.Conv2d(C5_size, feature_size, kernel_size=1, stride=1, padding=0)
    self.P5_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
    #self.P5_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

    # add P5 elementwise to C4
    self.P4_1 = nn.Conv2d(C4_size, feature_size, kernel_size=1, stride=1, padding=0)
    self.P4_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
    self.P4_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

    # add P4 elementwise to C3
    #self.P3_1 = nn.Conv2d(C3_size, feature_size, kernel_size=1, stride=1, padding=0)
    #self.P3_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
    #self.P3_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)


  def forward(self, inputs):
    C4, C5 = inputs

    P5_x = self.P5_1(C5)
    P5_upsampled_x = self.P5_upsampled(P5_x)
    #P5_x = self.P5_2(P5_x)

    P4_x = self.P4_1(C4)
    P4_x = P5_upsampled_x + P4_x
    P4_upsampled_x = self.P4_upsampled(P4_x)
    P4_x = self.P4_2(P4_x)

    #P3_x = self.P3_1(C3)
    #P3_x = P3_x + P4_upsampled_x
    #P3_x = self.P3_2(P3_x)

    return P4_x

def generate_stride_anchor_points(stride=16, row=3, line=3):
    row_step = stride / row
    line_step = stride / line

    x_points = (np.arange(1, line + 1) - 0.5) * line_step - stride / 2 # generate row*line points centered at (0,0)
    y_points = (np.arange(1, row + 1) - 0.5) * row_step - stride / 2

    x_coords, y_coords = np.meshgrid(x_points, y_points)

    anchor_points = np.dstack((x_coords.ravel(), y_coords.ravel()))

    return anchor_points

def shift(shape, stride, anchor_points):
    shift_x = (np.arange(0, shape[1]) + 0.5) * stride #generate H*W points, centered around the stride
    shift_y = (np.arange(0, shape[0]) + 0.5) * stride


    shift_x, shift_y = np.meshgrid(shift_x, shift_y)

    shifts = np.dstack((shift_x.ravel(), shift_y.ravel()))

    A = anchor_points.shape[1] #K
    K = shifts.shape[1] #H*W
    all_anchor_points = (anchor_points + shifts.transpose((1, 0, 2))) #for each point, sum shifts
    all_anchor_points = all_anchor_points.reshape((K * A, 2)) #reshape to (H*W*K, 2)

    return all_anchor_points

def generate_anchor_points(image_shape, stride=16, row=3, line=3):
    return shift(image_shape, stride, generate_stride_anchor_points(stride, row, line))

class AnchorPoints(nn.Module):
    def __init__(self, pyramid_levels=None, row=3, line=3):
        super(AnchorPoints, self).__init__()

        self.pyramid_levels = pyramid_levels

        self.strides = [2**x for x in self.pyramid_levels]

        self.row = row
        self.line = line

    def forward(self, image):
        image_shape = np.array(image.shape[2:]) #grab images width and height
        image_shapes = [(image_shape+x-1)//x for x in self.strides] #divide by stride size, +(x-1) ensures the result will be rounded up

        all_anchor_points = np.zeros((0, 2)).astype(np.float32) #dummy array with float32[2] type
        # get reference points for each level
        for imgShape, stride in zip(image_shapes, self.strides):
            all_anchor_points = np.append(all_anchor_points, generate_anchor_points(imgShape, stride, self.row, self.line), axis=0)

        all_anchor_points = np.expand_dims(all_anchor_points, axis=0)
        # send reference points to device
        if torch.cuda.is_available():
            return torch.from_numpy(all_anchor_points.astype(np.float32)).cuda()
        else:
            return torch.from_numpy(all_anchor_points.astype(np.float32))
        
class P2PNet(nn.Module):
    def __init__(self, backbone, row=2, line=2):
        super().__init__()
        self.backbone = backbone
        self.num_classes = 2
        # the number of all anchor points
        num_anchor_points = row * line

        self.regression = PointRegression(inputDim=256)
        self.classification = ConfidenceClassification(inputDim=256)
        self.anchor_points = AnchorPoints(pyramid_levels=[3,], row=row, line=line)

        self.fpn = Decoder(256, 512, 512)

    def forward(self, samples):
        features = self.backbone(samples)

        features_fpn = self.fpn([features[2], features[3]]) #now returns only one layer

        batch_size = features[0].shape[0]
        # run the regression and classification branch
        regression = self.regression(features_fpn) * 100 # Think it should be *8 cause downsampling
        classification = self.classification(features_fpn)
        anchor_points = self.anchor_points(samples).repeat(batch_size, 1, 1)
        # decode the points as prediction
        output_coord = regression + anchor_points
        output_class = classification

        return {'pred_logits': output_class, 'pred_points': output_coord}

class P2PNet(nn.Module):
    def __init__(self, backbone, row=2, line=2):
        super().__init__()
        self.backbone = backbone
        self.num_classes = 2
        # the number of all anchor points
        num_anchor_points = row * line

        self.regression = PointRegression(inputDim=256)
        self.classification = ConfidenceClassification(inputDim=256)
        self.anchor_points = AnchorPoints(pyramid_levels=[3,], row=row, line=line)

        self.fpn = Decoder(256, 512, 512)

    def forward(self, samples):
        features = self.backbone(samples)

        features_fpn = self.fpn([features[2], features[3]]) #now returns only one layer

        batch_size = features[0].shape[0]
        # run the regression and classification branch
        regression = self.regression(features_fpn) * 100 # Think it should be *8 cause downsampling
        classification = self.classification(features_fpn)
        anchor_points = self.anchor_points(samples).repeat(batch_size, 1, 1)
        # decode the points as prediction
        output_coord = regression + anchor_points
        output_class = classification

        return {'pred_logits': output_class, 'pred_points': output_coord}

class HungarianMatcher_Crowd(nn.Module):
    def __init__(self, classification_weight, distance_weight):
        super().__init__()
        self.classification_weight = classification_weight
        self.distance_weight = distance_weight
    @torch.no_grad()
    def forward(self, outputs, groundTruth):
        #outputs["pred_logits"].shape=[batch_Size, numPoints, 2]
        batchSize, numPredictedPoints = outputs["pred_logits"].shape[:2]

        probabilities=outputs["pred_logits"].flatten(0, 1).softmax(-1) #transform raw data into probabilities of being background or a person
        probabilities=probabilities[:, 0] #grab the probability of being background, the lower the better for matched point
        points=outputs["pred_points"].flatten(0, 1)
        #flattens all the training examples together so paralellization is faster

        gtPoints=[gtExample["point"] for gtExample in groundTruth] #grab the array containing the points of a traing example
        gtSizes=[len(gtExample) for gtExample in gtPoints] #compute the amount of points contained in an example
        gtPoints=torch.cat(gtPoints) #concatenate all points together, flattening the array

        distances=torch.cdist(points, gtPoints, p=2) #euclidean distance
        #note that every predicted point got matched with every gt point, this wastes computation, but is done to maximize parallelization

        cost=self.classification_weight*probabilities.unsqueeze(1)+self.distance_weight*distances
        #the lower the distance and the lower the attributed chance of that point being a background, the better
        cost=cost.view(batchSize, numPredictedPoints, -1).cpu() #unflattens and passes to cpu

        #before computing the matching, need to filter the cost by traing example back, as cost[i, j] contains the cost of matching point j against every gt point

        #spliting separate the matrix into chunks, the matrix goes from shape [batch size, num of points generated on example, num of points in all images]
        #to [batch size, batch size, num of points generated on example, number of points in that example]
        #indexing twice (c[i]) is needed as splting divides based on gt point, and we need to acess only the generated points correspondent to that example
        indices=[linear_sum_assignment(c[i]) for i, c in enumerate(cost.split(gtSizes, -1))]
        #convert to tensor, i and j are both lists where (i[x], j[x]) is the xth match
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]

class SetCriterion_Crowd(nn.Module):

    def __init__(self, matcher, weight_dict, eos_coef):
        super().__init__()
        self.matcher = matcher #Hang Matcher
        self.weight_dict = weight_dict #weights used to compute balance betwenn the two losses
        empty_weight = torch.ones(2)
        empty_weight[0] = eos_coef
        self.register_buffer('empty_weight', empty_weight) #weights used to balance the value of point not matched

    def loss_labels(self, outputs, targets, indices):
        generated_logits = outputs['pred_logits']
        idx = self._get_pred_point_idx(indices)

        target_classes = torch.full(generated_logits.shape[:2], 0,
                                    dtype=torch.int64, device=generated_logits.device)
        target_classes[idx] = 1 #points selected by the matching are of class 1

        return nn.functional.cross_entropy(generated_logits.transpose(1, 2), target_classes, self.empty_weight) #transposing to match the (batch, num classes, points) format expected by the function

    def loss_points(self, outputs, targets, indices):

        idx = self._get_pred_point_idx(indices)
        src_points = outputs['pred_points'][idx]
        target_points = torch.cat([t['point'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        return 2*F.mse_loss(src_points, target_points)

    def _get_pred_point_idx(self, indices):
        # indices are of the form [batch, (predicted, ground truth)]
        batch_idx = torch.cat([torch.full_like(pred, i) for i, (pred, _) in enumerate(indices)])
        #generate a list with (len 1º pred) zeros, (len 2º pred) ones ...
        pred_idx = torch.cat([pred for (pred, _) in indices])
        #pack all the pred together
        return batch_idx, pred_idx

    def forward(self, outputs, targets):
        indices = self.matcher(outputs, targets)

        return {
            'loss_ce': self.loss_labels(outputs, targets, indices),
            'loss_points': self.loss_points(outputs, targets, indices)
        }


# create the P2PNet model
def build(args, training):
    back = backbone()
    model = P2PNet(back, args["row"], args["line"])
    if not training:
        return model

    weight_dict = {'loss_ce': 1, 'loss_points': args["point_loss_coef"]}
    hungMatcher = HungarianMatcher_Crowd(classification_weight=args["set_cost_class"], distance_weight=args["set_cost_point"])
    criterion = SetCriterion_Crowd(matcher=hungMatcher, weight_dict=weight_dict, eos_coef=args["eos_coef"])

    return model, criterion