# --------------------------------------------------------
# Anchor loss with Wasserstein distance metric along with adaptive anchors 
# This code has been modified from the codes of the above repo.
# Original code by Dimity Miller motivated from https://github.com/dimitymiller/openset_detection

# Modifications by Your Prakash Mallick
# Copyright © 2024 Prakash Mallick, AIML
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from geomloss import SamplesLoss  # See also ImagesLoss, VolumesLoss

def anchor_cross_entropy(distances, 
                    label,
                    weight=None,
                    anchor_weight = 0.1,
                    num_classes = 20,
                    num_known_classes = 20,
                    reduction='mean',
                    avg_factor=None,
                    class_weight=None):
    
        """Calculate the CrossEntropy loss.

        Args:
            pred (torch.Tensor): The prediction with shape (N, C), C is the number
                of classes.
            label (torch.Tensor): The learning label of the prediction.
            weight (torch.Tensor, optional): Sample-wise loss weight.
            reduction (str, optional): The method used to reduce the loss.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            class_weight (list[float], optional): The weight for each class.

        Returns:
            torch.Tensor: The calculated loss
        """
        # element-wise losses
        


        if weight is not None:
            weight = weight.float()


        if len(label.size()) > 1:
            label = torch.reshape(label, (-1, num_classes))
            label = torch.argmax(label, dim = 1)
            label = label.long()

        #don't apply to background classes
        #mask = label != num_classes
        # Prakash changed : don't apply to unknown classes and background classes
        mask = (label >= 0) & (label < num_known_classes)
        if torch.sum(mask) != 0:

            label = label[mask]

            distances = distances[mask]
            #batch_size, num_elements = distances.shape
            #indices = (torch.arange(0, batch_size) * num_elements).cuda() + label
            # Use advanced indexing to gather elements from 'distances'
            #gathered_elements = distances.view(-1)[indices]
            loss_a = torch.gather(distances, 1, label.reshape(-1, 1)).reshape(-1)
            if weight != None:
                weight = weight.reshape(-1)[mask]
                loss_a *= weight

            if reduction == 'mean':

                avg_factor = torch.sum(mask)
                if avg_factor is not None:
                    loss_a = loss_a.sum()/avg_factor
                else:
                    loss_a = torch.mean(loss_a)
            else:
                loss_a = torch.sum(loss_a)
        else:
            # Preserve device, dtype, and a valid autograd connection.
            loss_a = distances.sum() * 0.0

        return   (anchor_weight*loss_a)

def set_anchors(num_classes, val=5.0, centered=False):
        #plus one to account for background class
        anch = torch.diag(torch.ones(num_classes+1)*val)
        anch = torch.where(anch != 0, anch, torch.Tensor([-1*val]))
        if centered:
            anch = anch - anch.mean(dim=0, keepdim=True)
        # Device placement belongs to nn.Module.to(). Registering this tensor as
        # a buffer below makes it part of state_dict/DDP while keeping it fixed.
        return anch


class AnchorwCrossEntropyLoss(nn.Module):

    def __init__(self,
                 reduction='mean',
                 class_weight=None,
                 loss_weight=1.0, anchor_weight=1.0, num_classes=20,
                 num_known_classes=20, class_specific=False,
                 anchor_value=5.0, centered=False, project_logits=False):

        super(AnchorwCrossEntropyLoss, self).__init__()

        self.reduction = reduction
        self.loss_weight = loss_weight
        self.class_weight = class_weight

        self.num_classes = num_classes
        self.num_known_classes = num_known_classes
        self.anchor_weight = anchor_weight
        # class_specific=True implements the per-class objective stated in the
        # paper, L_CWA = sum_i W(L_i, A_{y_i}): each proposal's distance to each
        # class anchor is computed separately. The default (False) preserves the
        # original behaviour, where one Sinkhorn value per proposal (its logit
        # vector, repeated, against the full anchor set) is broadcast across all
        # classes and is therefore label-independent.
        self.class_specific = class_specific
        self.anchor_value = float(anchor_value)
        self.centered = bool(centered)
        self.project_logits = bool(project_logits)
        if self.project_logits and not (self.centered and self.class_specific):
            raise ValueError("Projected CWA requires centered, class-specific anchors")

        self.register_buffer(
            'anchors', set_anchors(num_classes, self.anchor_value, self.centered))


    def euclideanDistanceAdaptiveAnc(self, logits):
        #plus one to account for background clss logit

        logits = logits.view(-1, self.num_classes+1)
        #self.anchors = set_anchors(self.num_classes, val= torch.mean(logits).cpu().detach().numpy()  )
        n = logits.size(0)
        m = self.anchors.size(0)
        d = logits.size(1)

        # Define the input measures
        x = logits.detach().requires_grad_(True)  
        y = self.anchors.detach().requires_grad_(True)  

        # Define the Sinkhorn distance
        loss = SamplesLoss("sinkhorn", p=1, blur=0.1, scaling=0.5, backend="tensorized")

        # Compute the Sinkhorn distance between x and y
        dist = loss(x, y)

        # Compute the derivative of the Sinkhorn distance with respect to x
        mean_dist = dist.mean()
        mean_dist.backward(retain_graph=True)
        grad_y = y.grad

        temp = self.anchors - (0.002 * grad_y)
        with torch.no_grad():
            self.anchors.copy_(temp.detach())

        x = logits.unsqueeze(1).expand(n, m, d)
        #anchors = self.anchors.unsqueeze(0).expand(n, m, d)

        dist_wass = dist.unsqueeze(-1).unsqueeze(-1).expand(x.shape[0],self.num_classes,1).squeeze(-1)#.shape
        #for i in range(2048):
        #    a[i]=loss(x[i,:,:],anchors[i,:,:])
        #pdb.set_trace()
        #dist_wass = None
        #dists = torch.norm( x-anchors, 2, 2)
        #del grad_x
        del grad_y
        # Clear the gradient buffers
        x.grad = None
        y.grad = None
        del x,y, temp
        return dist_wass



    def classSpecificDistances(self, logits):
        """Per-class anchor distances W(L_i, A_y) for every proposal i and class y.

        Each (logit, anchor) pair is a single-point (Dirac) measure, for which the
        Sinkhorn value reduces exactly to the ground cost: the only feasible 1x1
        transport plan is T=[1] with entropy H(T)=0, so OT_nu = <T,M> and the
        debiasing terms vanish. Note geomloss's p=1 convention is the Euclidean
        distance ||L_i - A_y||_2 (p is the exponent of the Euclidean norm), not
        the L1 norm as stated in the paper text.
        Returns a tensor of shape (n, num_classes), i.e. one distance per known
        class anchor, so that the gathered value in anchor_cross_entropy depends
        on the ground-truth label (unlike the default broadcast computation).
        """

        logits = logits.view(-1, self.num_classes+1)
        # For Dirac pairs the Sinkhorn divergence is exactly the Euclidean
        # ground cost. Computing it directly avoids materialising n*m separate
        # one-point measures, which is especially important for RetinaNet's
        # much larger dense-anchor batches.
        anchors = self.anchors
        if self.project_logits:
            # Apply P on the score axis only. Do not mutate detector logits or buffers.
            logits = logits - logits.mean(dim=-1, keepdim=True)
            anchors = anchors - anchors.mean(dim=-1, keepdim=True)
        dist = torch.cdist(logits, anchors, p=2)
        return dist[:, :self.num_classes]

    def euclideanDistance(self, logits):
        #plus one to account for background clss logit

        logits = logits.view(-1, self.num_classes+1)
        #self.anchors = set_anchors(self.num_classes, val= torch.mean(logits).cpu().detach().numpy()  )
        n = logits.size()[0]
        m = self.anchors.size()[0]
        d = logits.size()[1]

        x = logits.unsqueeze(1).expand(n, m, d).contiguous()

        anchors = self.anchors.unsqueeze(0).expand(n, m, d).contiguous()

        # Define a Sinkhorn (~Wasserstein) loss between sampled measures
        loss = SamplesLoss("sinkhorn", p=1, blur=0.1, scaling=0.5, backend="tensorized")
        dist_wass = loss(x,anchors)

        dist_wass = dist_wass.unsqueeze(-1).unsqueeze(-1).expand(x.shape[0],self.num_classes,1).squeeze(-1)#.shape
        #for i in range(2048):
        #    a[i]=loss(x[i,:,:],anchors[i,:,:])

        #dist_wass = None
        dists = torch.norm(x-anchors, 2, 2)

        return  dists,dist_wass

    def forward(self,
                cls_score,
                label,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        """Forward function.

        Args:
            cls_score (torch.Tensor): The prediction.
            label (torch.Tensor): The learning label of the prediction.
            weight (torch.Tensor, optional): Sample-wise loss weight.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction (str, optional): The method used to reduce the loss.
                Options are "none", "mean" and "sum".
        Returns:
            torch.Tensor: The calculated loss
        """
        
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if self.class_weight is not None:
            class_weight = cls_score.new_tensor(
                self.class_weight, device=cls_score.device)
        else:
            class_weight = None

        if self.class_specific:
            distances = self.classSpecificDistances(cls_score)
        else:
            _ , distances = self.euclideanDistance(cls_score)


        # distances = self.euclideanDistance(cls_score[:, :-1])
        #loss_odin = odin_loss(cls_score,label)
        
        loss_cls = self.loss_weight * anchor_cross_entropy(
            distances, 
            label,
            weight = weight,
            num_classes = self.num_classes,
            num_known_classes = self.num_known_classes,
            anchor_weight = self.anchor_weight,
            class_weight=class_weight,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)

        return loss_cls
