# HCL Change: upweight confused digit classes 1,6,7,8 (from confusion-matrix analysis)
for _d in (1, 6, 7, 8):
    weights_d2[_d] = float(__import__("os").environ.get(f"DIGIT_W_{_d}", "1.5"))
weights_d1 = torch.ones(10).to(torch.device("cuda"))  # HCL Change: digit1 has no blank class, so size 10
for _d in (1, 6, 7, 8):
    weights_d1[_d] = float(__import__("os").environ.get(f"DIGIT_W_{_d}", "1.5"))



    self.criterion1  = nn.CrossEntropyLoss(weight=weights_d1, ignore_index=-100)  # HCL Change
