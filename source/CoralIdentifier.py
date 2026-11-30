# TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2019
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License (http://www.gnu.org/licenses/gpl.txt)
# for more details.

"""
Tell which coral an outline is of.

A network (DINOv2) describes the outline, as a whole and in its details at a fixed scale, and a small classifier trained
on outlined corals of the Caribbean gives a probability to each species. When none is likely enough the probabilities of
the species of a genus are taken together, and if not even that is likely enough the outline is left alone.

The colours of a map are stretched before anything else, as they change a lot from a survey to another. The classifier
can also be tuned on the outlines of a map that have a class already.
"""

import copy
import os

import cv2
import numpy as np
import torch
from torch import nn

from source.VisionTransformer import MEAN, PATCH, STD, fromWeights

MODEL_FILE = "coral_identifier.pth"

# side of the images the network is shown
SIZE = 252

# the whole coral, with some of what is around it, and no less than this (mm)
FIT_MARGIN = 1.3
FIT_LEAST_MM = 32.0

# its details: places this wide (mm), and how far from the border another one must be to be added
DETAIL_MM = 126.0
MAX_DETAILS = 3
DETAIL_INSIDE = 0.45

# the colours of a map: these percentiles are stretched to these values
PERCENTILES = (2, 98)
STRETCHED = (8.0, 247.0)
LEAST_RANGE = 12.0
BALANCE_OUTLINES = 300
BALANCE_STEP = 9

# a piece of map larger than this is reduced at once
MAX_PIECE = 1024
REDUCED_PIECE = 756

BATCH = 32

# tuning on the outlines of the map that have a class
TUNE_LEAST = 10
TUNE_STEPS = 150
TUNE_RATE = 3e-4
TUNE_PULL = 0.02

# a class for the species of a genus that cannot be told apart: (class, what the names of the species begin with)
GENERA = (("Orbicella_sp.", "Orbicella_"), ("Agaricia_sp.", "Agaricia_"), ("Madracis_sp.", "Madracis_"),
          ("Millepora_sp.", "Millepora_"), ("Mycetophyllia_sp.", "Mycetophyllia_"), ("Scolymia_sp.", "Scolymia_"))
DIGITATE = "Digitate_Porites"
DIGITATE_SPECIES = ("Porites_porites", "Porites_furcata", "Porites_divaricata")

# classes that say nothing of the coral
UNKNOWN = ("Empty", "Unidentified_coral")


def genusClass(name):
    """
    The class of the genus of a species (the class itself, if it is one), or None.
    """
    if name == DIGITATE or name in DIGITATE_SPECIES:
        return DIGITATE
    for genus, beginning in GENERA:
        if name.startswith(beginning):
            return genus
    return None


def isGenus(name):
    return name == genusClass(name)


class Answer(object):
    """
    What was made of an outline.
    """

    def __init__(self, name, confidence, guesses):

        self.name = name                # the class to give it, or None to leave it
        self.confidence = confidence    # how likely that is to be right (of the best guess, if it is left)
        self.guesses = guesses          # the best guesses: (class, probability)


class Pieces(object):
    """
    The pieces of map an outline is judged from.
    """

    def __init__(self, whole, whole_mask, details, shape):

        self.whole = whole              # RGB image
        self.whole_mask = whole_mask
        self.details = details          # list of (image, mask)
        self.shape = shape              # size and form


# ---------------------------------------------------------------------- the pieces of map

def cutPieces(read, mask, left, top, pixel_size):
    """
    :param read: function (left, top, side, size) that returns a square of the map, as an RGB array of the given size
    :param mask: the outline, as a mask whose corner is at (left, top) of the map
    """

    mask = (mask > 0).astype(np.uint8)
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        return None

    x0, x1, y0, y1 = columns.min(), columns.max() + 1, rows.min(), rows.max() + 1
    side = max(x1 - x0, y1 - y0)
    cx, cy = left + (x0 + x1) / 2.0, top + (y0 + y1) / 2.0

    s = int(max(round(FIT_LEAST_MM / pixel_size), np.ceil(side * FIT_MARGIN)))
    fx, fy = int(cx - s / 2.0), int(cy - s / 2.0)
    whole = read(fx, fy, s, SIZE)
    whole_mask = placed(mask, left, top, fx, fy, s)

    d = max(8, int(round(DETAIL_MM / pixel_size)))
    inside = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    details = []
    for i in range(MAX_DETAILS):
        row, column = np.unravel_index(inside.argmax(), inside.shape)
        if i > 0 and inside[row, column] < DETAIL_INSIDE * d:
            break
        dx, dy = int(left + column - d / 2.0), int(top + row - d / 2.0)
        details.append((read(dx, dy, d, SIZE), placed(mask, left, top, dx, dy, d)))
        cv2.circle(inside, (int(column), int(row)), int(0.7 * d), 0, -1)

    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(contour))
    perimeter = cv2.arcLength(contour, True)
    area = float(mask.sum())
    shape = [np.log(area * pixel_size * pixel_size), np.log(side * pixel_size),
             cv2.contourArea(contour) / max(1.0, hull),
             4.0 * np.pi * cv2.contourArea(contour) / max(1.0, perimeter * perimeter),
             area / float((x1 - x0) * (y1 - y0))]

    return Pieces(whole, whole_mask, details, np.array(shape, np.float32))


def placed(mask, left, top, x, y, side):
    """
    A mask as it is in a square of the map.
    """
    k = SIZE / float(side)
    m = np.float32([[k, 0, (left - x) * k], [0, k, (top - y) * k]])
    return cv2.warpAffine(mask, m, (SIZE, SIZE), flags=cv2.INTER_NEAREST)


def resized(image, size):
    interpolation = cv2.INTER_AREA if image.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


def colourRange(images):
    """
    The range of the colours of a map, per channel, from pieces of it.
    """
    pixels = np.concatenate([image[::BALANCE_STEP, ::BALANCE_STEP].reshape(-1, 3) for image in images])
    low, high = np.percentile(pixels.astype(np.float32), PERCENTILES, axis=0)
    return low, high


def stretched(image, colours):

    low, high = colours
    a, b = STRETCHED
    image = (image.astype(np.float32) - low) / np.maximum(high - low, LEAST_RANGE) * (b - a) + a
    return np.clip(image, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------- the identifier

class CoralIdentifier(object):

    def __init__(self, filename, device):

        # only tensors, numbers and strings are read: a model file cannot run anything
        data = torch.load(filename, map_location="cpu", weights_only=True)

        self.device = device
        self.classes = list(data["classes"])
        self.network = fromWeights({k: v.float() for k, v in data["network"].items()}).eval().to(device)
        self.heads = [self.makeHead(head).eval().to(device) for head in data["heads"]]
        self.mean = data["mean"].float().numpy()
        self.deviation = data["deviation"].float().numpy()
        self.temperature = float(data["temperature"])
        self.tuned_temperature = float(data.get("tuned_temperature", self.temperature))
        self.balance = bool(data["balance"])
        self.levels = [tuple(level) for level in data["levels"]]    # (threshold, share filled in, share right)
        self.tuned_levels = [tuple(level) for level in data.get("tuned_levels", data["levels"])]
        self.tuned = False

    @staticmethod
    def makeHead(weights):

        inputs, hidden = weights["1.weight"].shape[1], weights["1.weight"].shape[0]
        outputs = weights["4.weight"].shape[0]
        head = nn.Sequential(nn.Dropout(0.2), nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(0.4),
                             nn.Linear(hidden, outputs))
        head.load_state_dict({k: v.float() for k, v in weights.items()})
        return head

    # ------------------------------------------------------------------ from pieces to numbers

    @torch.no_grad()
    def describe(self, pieces, colours=None):
        """
        The numbers that describe some outlines, from their pieces (an N x D array).
        """

        images, masks, owners = [], [], []
        for i, piece in enumerate(pieces):
            for j, (image, mask) in enumerate([(piece.whole, piece.whole_mask)] + piece.details):
                if colours is not None and self.balance:
                    image = stretched(image, colours)
                images.append(image)
                masks.append(mask)
                owners.append((i, j > 0))

        patches = SIZE // PATCH
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        vectors = []
        for start in range(0, len(images), BATCH):
            x = torch.from_numpy(np.stack(images[start:start + BATCH])).permute(0, 3, 1, 2)
            x = x.float().to(self.device) / 255.0
            whole, parts = self.network((x - mean) / std)
            weights = [cv2.resize((m > 0).astype(np.float32), (patches, patches), interpolation=cv2.INTER_AREA)
                       for m in masks[start:start + BATCH]]
            weights = torch.from_numpy(np.stack(weights)).to(self.device)[..., None] + 1e-4
            inside = (parts * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2))
            vectors.append(torch.cat((whole, inside), dim=1).float().cpu().numpy())
        vectors = np.concatenate(vectors)

        d = vectors.shape[1]
        features = np.zeros((len(pieces), 2 * d), np.float32)
        for (i, detail), vector in zip(owners, vectors):
            if detail:
                features[i, d:] += vector / len(pieces[i].details)
            else:
                features[i, :d] = vector

        features = np.concatenate((features, np.stack([piece.shape for piece in pieces])), axis=1)
        return ((features - self.mean) / self.deviation).astype(np.float32)

    # ------------------------------------------------------------------ from numbers to classes

    @torch.no_grad()
    def probabilities(self, features):

        x = torch.from_numpy(features).to(self.device)
        temperature = self.tuned_temperature if self.tuned else self.temperature
        logits = sum(torch.log_softmax(head(x), dim=-1) for head in self.heads) / len(self.heads)
        return torch.softmax(logits / temperature, dim=-1).cpu().numpy()

    def targets(self, names):
        """
        The classes each name may be, as rows of zeros and ones: one, or the species of a genus; none if not known.
        """
        rows = np.zeros((len(names), len(self.classes)), np.float32)
        for i, name in enumerate(names):
            if name in self.classes:
                rows[i, self.classes.index(name)] = 1
            elif isGenus(name):
                rows[i, self.species(name)] = 1
        return rows

    def species(self, genus):
        return [i for i, name in enumerate(self.classes) if name != genus and genusClass(name) == genus]

    def tune(self, features, names):
        """
        Learn from outlines that have a class. Returns how many were of use.
        """

        targets = self.targets(names)
        useful = targets.sum(axis=1) > 0
        if useful.sum() < TUNE_LEAST:
            return 0

        torch.manual_seed(0)
        x = torch.from_numpy(features[useful]).to(self.device)
        t = torch.from_numpy(targets[useful]).to(self.device)
        counts = t.sum(dim=0).clamp(min=1)
        weights = (t / counts.sqrt() / t.sum(dim=1, keepdim=True)).sum(dim=1).cpu()
        weights = weights / weights.sum()
        batch = min(128, 2 * len(weights))

        tuned = []
        for head in self.heads:
            head = copy.deepcopy(head).train()
            start = [p.detach().clone() for p in head.parameters()]
            optimizer = torch.optim.AdamW(head.parameters(), lr=TUNE_RATE, weight_decay=0)
            for _ in range(TUNE_STEPS):
                b = torch.multinomial(weights, batch, replacement=True).to(self.device)
                logs = torch.log_softmax(head(x[b]), dim=-1)
                loss = -torch.logsumexp(logs + torch.log(t[b] + 1e-12), dim=-1).mean()
                # not far from what it knew
                loss = loss + TUNE_PULL * sum(((p - q) ** 2).sum() for p, q in zip(head.parameters(), start))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            tuned.append(head.eval())

        self.heads = tuned
        self.tuned = True
        return int(useful.sum())

    def answer(self, probabilities, threshold, use_genus=True, allowed=None):
        """
        What to make of an outline.

        :param allowed: the classes of the dictionary of the project; others are never given
        """

        order = np.argsort(-probabilities)
        guesses = [(self.classes[i], float(probabilities[i])) for i in order[:5]]
        best, confidence = guesses[0]
        genus = genusClass(best)

        together = 0.0
        if genus is not None:
            species = self.species(genus)
            if len(species) >= 2:
                together = float(probabilities[species].sum())

        if confidence >= threshold and (allowed is None or best in allowed):
            return Answer(best, confidence, guesses)
        if use_genus and together >= threshold and (allowed is None or genus in allowed):
            return Answer(genus, together, guesses)
        return Answer(None, confidence, guesses)


def expected(levels, threshold):
    """
    What to expect at a threshold: (share filled in, share right), on reefs the classifier has never seen.
    """
    thresholds = [level[0] for level in levels]
    return (float(np.interp(threshold, thresholds, [level[1] for level in levels])),
            float(np.interp(threshold, thresholds, [level[2] for level in levels])))


def thresholdFor(levels, right):
    """
    The threshold at which the given share is right, or the highest one known.
    """
    for threshold, _, share in levels:
        if share >= right:
            return threshold
    return levels[-1][0]


def modelPath(taglab_dir):
    return os.path.join(taglab_dir, "models", MODEL_FILE)
