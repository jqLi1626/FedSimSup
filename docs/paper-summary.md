# Paper summary

**Personalized Federated Learning under Local Supervision** was published at
ICCV 2025 (pp. 4069–4079) by Qiqi Liu, Jiaqiang Li, Yuchen Liu, Yaochu Jin,
Lingjuan Lyu, Xiaohu Wu, and Han Yu.

## Problem

When client label distributions are statistically heterogeneous, repeatedly
replacing a local model with a single global average can cause divergence or
erase useful local structure. The paper asks how a client can benefit from
collaboration without blindly accepting every global update.

## Proposal

FedSimSup separates the local model into a private supervisor and an
inter-learning model. The supervisor is updated from local data and is never
uploaded. It provides logits that guide the inter-learning model during the
second local optimization stage. The server maintains one inter-learning state
per client and uses cosine similarity of label proportions to choose which
participating clients should influence an inactive client.

## Datasets

The [training guide](training.md) covers CIFAR-10, CIFAR-100, FEMNIST
and ImageNet. The Flower release of FEMNIST contains 814,277 examples.
The supplement lists 805,263 examples. Both have 3,597 writers. The
FEMNIST loader uses the Flower release with one client per writer.

## Supervisors

The [heterogeneous supervisor option](experiments.md#heterogeneous-supervisors)
uses [ImageNet-pretrained DeiT-Tiny](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k)
for the Transformer branch. This checkpoint is an implementation choice.
The paper specifies a pretrained Transformer without identifying its weights.

## References

[paper PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_Personalized_Federated_Learning_under_Local_Supervision_ICCV_2025_paper.pdf),
[supplementary material](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Liu_Personalized_Federated_Learning_ICCV_2025_supplemental.pdf),
and [project repository](https://github.com/jqLi1626/FedSimSup).
