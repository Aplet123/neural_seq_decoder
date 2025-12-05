import os
import pickle
import time

from edit_distance import SequenceMatcher
import hydra
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .model import GRUDecoder
from .model import ARDecoder
from .dataset import SpeechDataset

def log_z_transform(neural_feats: torch.Tensor) -> torch.Tensor:
    x = torch.sign(neural_feats) * torch.log1p(torch.abs(neural_feats))

    mu = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True) + 1e-6
    x = (x - mu) / std

    return x

def getDatasetLoaders(
    datasetName,
    batchSize,
):
    with open(datasetName, "rb") as handle:
        loadedData = pickle.load(handle)

    def _padding(batch):
        X, y, X_lens, y_lens, days = zip(*batch)
        X_padded = pad_sequence(X, batch_first=True, padding_value=0)
        y_padded = pad_sequence(y, batch_first=True, padding_value=0)

        return (
            X_padded,
            y_padded,
            torch.stack(X_lens),
            torch.stack(y_lens),
            torch.stack(days),
        )

    train_ds = SpeechDataset(loadedData["train"], transform=log_z_transform)
    test_ds = SpeechDataset(loadedData["test"], transform=log_z_transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=batchSize,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=_padding,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=_padding,
    )

    return train_loader, test_loader, loadedData

def trainModel(args):
    os.makedirs(args["outputDir"], exist_ok=True)
    torch.manual_seed(args["seed"])
    np.random.seed(args["seed"])
    device = "cuda"

    with open(args["outputDir"] + "/args", "wb") as file:
        pickle.dump(args, file)

    trainLoader, testLoader, loadedData = getDatasetLoaders(
        args["datasetPath"],
        args["batchSize"],
    )

    # model = GRUDecoder(
    #     neural_dim=args["nInputFeatures"],
    #     n_classes=args["nClasses"],
    #     hidden_dim=args["nUnits"],
    #     layer_dim=args["nLayers"],
    #     nDays=len(loadedData["train"]),
    #     dropout=args["dropout"],
    #     device=device,
    #     strideLen=args["strideLen"],
    #     kernelLen=args["kernelLen"],
    #     gaussianSmoothWidth=args["gaussianSmoothWidth"],
    #     bidirectional=args["bidirectional"],
    # ).to(device)

    # loss_ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    model = ARDecoder(
        neural_dim=args["nInputFeatures"],
        n_classes=args["nClasses"],
        hidden_dim=args["nUnits"],
        layer_dim=args["nLayers"],
        nDays=len(loadedData["train"]),
        dropout=args["dropout"],
        device=device,
        strideLen=args["strideLen"],
        kernelLen=args["kernelLen"],
        gaussianSmoothWidth=args["gaussianSmoothWidth"],
        nhead=args["nHeads"]
    ).to(device)
    loss_ce = torch.nn.CrossEntropyLoss(ignore_index=0)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args["lrStart"],
        betas=(0.9, 0.999),
        eps=0.1,
        weight_decay=args["l2_decay"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args["lrStart"],
        betas=(0.9, 0.999),
        eps=0.1,
        weight_decay=args["l2_decay"]
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=args["lrEnd"] / args["lrStart"],
        total_iters=args["nBatch"],
    )

    # --train--
    testLoss = []
    testCER = []
    startTime = time.time()
    windowed_train_losses = []
    for batch in range(args["nBatch"]):
        model.train()

        X, y, X_len, y_len, dayIdx = next(iter(trainLoader))
        X, y, X_len, y_len, dayIdx = (
            X.to(device),
            y.to(device),
            X_len.to(device),
            y_len.to(device),
            dayIdx.to(device),
        )

        # Noise augmentation is faster on GPU
        if args["whiteNoiseSD"] > 0:
            X += torch.randn(X.shape, device=device) * args["whiteNoiseSD"]

        if args["constantOffsetSD"] > 0:
            X += (
                torch.randn([X.shape[0], 1, X.shape[2]], device=device)
                * args["constantOffsetSD"]
            )

        # Compute prediction error
        # pred = model.forward(X, dayIdx)

        # loss = loss_ctc(
        #     torch.permute(pred.log_softmax(2), [1, 0, 2]),
        #     y,
        #     ((X_len - model.kernelLen) / model.strideLen).to(torch.int32),
        #     y_len,
        # )
        # loss = torch.sum(loss)
        # AR start
        tgt_in = y[:, :-1]
        tgt_out = y[:, 1:]

        ar_logits, _ = model.forward(X, dayIdx, tgt_in)   
        B, T_dec, V = ar_logits.shape

        loss = loss_ce(
            ar_logits.reshape(B * T_dec, V),
            tgt_out.reshape(B * T_dec).long(),
        )

        windowed_train_losses.append(loss.cpu().detach().numpy())
        # AR end
        #windowed_train_losses.append(loss.cpu().detach().numpy())
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        # print(endTime - startTime)

        # Eval
        if batch % 100 == 0:
            with torch.no_grad():
                model.eval()
                allLoss = []
                total_edit_distance = 0
                total_seq_length = 0
                for X, y, X_len, y_len, testDayIdx in testLoader:
                    X, y, X_len, y_len, testDayIdx = (
                        X.to(device),
                        y.to(device),
                        X_len.to(device),
                        y_len.to(device),
                        testDayIdx.to(device),
                    )

                    # pred = model.forward(X, testDayIdx)
                    # loss = loss_ctc(
                    #     torch.permute(pred.log_softmax(2), [1, 0, 2]),
                    #     y,
                    #     ((X_len - model.kernelLen) / model.strideLen).to(torch.int32),
                    #     y_len,
                    # )
                    # loss = torch.sum(loss)
                    # allLoss.append(loss.cpu().detach().numpy())

                    # adjustedLens = ((X_len - model.kernelLen) / model.strideLen).to(
                    #     torch.int32
                    # )
                    # for iterIdx in range(pred.shape[0]):
                    #     decodedSeq = torch.argmax(
                    #         torch.tensor(pred[iterIdx, 0 : adjustedLens[iterIdx], :]),
                    #         dim=-1,
                    #     )  # [num_seq,]
                    #     decodedSeq = torch.unique_consecutive(decodedSeq, dim=-1)
                    #     decodedSeq = decodedSeq.cpu().detach().numpy()
                    #     decodedSeq = np.array([i for i in decodedSeq if i != 0])

                    #     trueSeq = np.array(
                    #         y[iterIdx][0 : y_len[iterIdx]].cpu().detach()
                    #     )
                    # AR start
                    tgt_in = y[:, :-1]
                    tgt_out = y[:, 1:]

                    ar_logits, _ = model.forward(X, testDayIdx, tgt_in)   # ignore CTC branch
                    B_eval, T_dec, V = ar_logits.shape

                    loss_ce_val = loss_ce(
                        ar_logits.reshape(B_eval * T_dec, V),
                        tgt_out.reshape(B_eval * T_dec).long(),
                    )
                    allLoss.append(loss_ce_val.cpu().detach().numpy())
                
                    for iterIdx in range(B_eval):
                        T_eff = (y_len[iterIdx] - 1).item()
                        logits_seq = ar_logits[iterIdx, :T_eff, :]        # (T_eff, V)
                        decoded = torch.argmax(logits_seq, dim=-1)        # (T_eff,)
                        decoded = decoded.cpu().detach().numpy()
                        decoded = np.array([i for i in decoded if i != 0])

                        trueSeq = np.array(
                            y[iterIdx][0 : y_len[iterIdx]].cpu().detach()
                        )

                        matcher = SequenceMatcher(
                            a=trueSeq.tolist(), b=decoded.tolist()
                        )
                        total_edit_distance += matcher.distance()
                        total_seq_length += len(trueSeq)
                # AR end  
                    # for iterIdx in range(pred.shape[0]):
                    #     decodedSeq = torch.argmax(
                    #     torch.tensor(pred[iterIdx, 0 : adjustedLens[iterIdx], :]),
                    #     dim=-1,
                    # )
                    # decodedSeq = torch.unique_consecutive(decodedSeq, dim=-1)
                    # decodedSeq = decodedSeq.cpu().detach().numpy()
                    # decodedSeq = np.array([i for i in decodedSeq if i != 0])

                    # trueSeq = np.array(
                    #     y[iterIdx][0 : y_len[iterIdx]].cpu().detach()
                    # )

                    # matcher = SequenceMatcher(
                    #     a=trueSeq.tolist(), b=decodedSeq.tolist()
                    # )
                    # total_edit_distance += matcher.distance()
                    # total_seq_length += len(trueSeq)

                avgDayLoss = np.sum(allLoss) / len(testLoader)
                cer = total_edit_distance / total_seq_length

                train_loss = np.mean(windowed_train_losses)
                windowed_train_losses.clear()
                endTime = time.time()
                print(
                    f"batch {batch}, train loss: {train_loss:>7f}, ctc loss: {avgDayLoss:>7f}, cer: {cer:>7f}, time/batch: {(endTime - startTime)/100:>7.3f}"
                )
                startTime = time.time()

            if len(testCER) > 0 and cer < np.min(testCER):
                torch.save(model.state_dict(), args["outputDir"] + "/modelWeights")
            testLoss.append(avgDayLoss)
            testCER.append(cer)

            tStats = {}
            tStats["testLoss"] = np.array(testLoss)
            tStats["testCER"] = np.array(testCER)

            with open(args["outputDir"] + "/trainingStats", "wb") as file:
                pickle.dump(tStats, file)


def loadModel(modelDir, nInputLayers=24, device="cuda"):
    modelWeightPath = modelDir + "/modelWeights"
    with open(modelDir + "/args", "rb") as handle:
        args = pickle.load(handle)

    # model = GRUDecoder(
    #     neural_dim=args["nInputFeatures"],
    #     n_classes=args["nClasses"],
    #     hidden_dim=args["nUnits"],
    #     layer_dim=args["nLayers"],
    #     nDays=nInputLayers,
    #     dropout=args["dropout"],
    #     device=device,
    #     strideLen=args["strideLen"],
    #     kernelLen=args["kernelLen"],
    #     gaussianSmoothWidth=args["gaussianSmoothWidth"],
    #     bidirectional=args["bidirectional"],
    # ).to(device)
    model = ARDecoder(
        neural_dim=args["nInputFeatures"],
        n_classes=args["nClasses"],
        hidden_dim=args["nUnits"],
        layer_dim=args["nLayers"],
        nDays=nInputLayers,
        dropout=args["dropout"],
        device=device,
        strideLen=args["strideLen"],
        kernelLen=args["kernelLen"],
        gaussianSmoothWidth=args["gaussianSmoothWidth"],
    ).to(device)

    model.load_state_dict(torch.load(modelWeightPath, map_location=device))
    return model


@hydra.main(version_base="1.1", config_path="conf", config_name="config")
def main(cfg):
    cfg.outputDir = os.getcwd()
    trainModel(cfg)

if __name__ == "__main__":
    main()