%% Validering af YOLOv8s-OBB

% Analysen sammenligner batch 16 og 24 ud fra validerings-mAP50–95 pr. epoke. Den bedste model vælges automatisk til tærskelanalyserne. Confidence-kurven viser precision, recall og F1 ved fast IoU 0,50. Kør hele Live Scriptet med Run i MATLAB.

% Sammenlign de to forsøg, og vælg modellen med højest validerings-mAP50-95.
% Set OBB_DATA_ROOT to a private asset folder containing data/ if needed.
projectRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
assetRoot = getenv('OBB_DATA_ROOT');
if isempty(assetRoot)
    assetRoot = projectRoot;
end
obbFolder = fullfile(assetRoot, 'data', 'output', 'obb');
runNames = {'obb_original_e50_b16_20261126', 'obb_50epo_24batch'};
batchSizes = [16; 24];
trainingMaps = cell(numel(runNames), 1);
bestMaps = zeros(numel(runNames), 1);
bestEpochs = zeros(numel(runNames), 1);
for k = 1:numel(runNames)
    mapFile = fullfile(obbFolder, runNames{k}, 'training', 'matlab_training_map.csv');
    trainingMaps{k} = sortrows(readtable(mapFile), 'epoch');
    [bestMaps(k), bestIndex] = max(trainingMaps{k}.map50_95);
    bestEpochs(k) = trainingMaps{k}.epoch(bestIndex);
end
[bestMap, selectedRun] = max(bestMaps);
runName = runNames{selectedRun};
selectedBatch = batchSizes(selectedRun);
bestEpoch = bestEpochs(selectedRun);
runFolder = fullfile(obbFolder, runName);
csvFolder = fullfile(runFolder, 'val');
assert(isfile(fullfile(csvFolder, 'threshold_grid.csv')), ...
    'Fandt ikke valideringsgriddet for batch %d: %s.', selectedBatch, csvFolder);
gridData = readtable(fullfile(csvFolder, 'threshold_grid.csv'));
iouSlice = sortrows(readtable(fullfile(csvFolder, 'matlab_iou_curve.csv')), 'iou');
comparison = table(batchSizes, bestEpochs, 100 * bestMaps, ...
    'VariableNames', {'Batch', 'BedsteEpoke', 'BedsteMAP50_95_pct'});
disp(comparison);
fprintf('Valgt model: batch %d, epoke %d, mAP50-95 = %.3f %%\n', ...
    selectedBatch, bestEpoch, 100 * bestMap);

%% Trænings- og valideringskurver

% Hver graf viser en type fejl: boksens placering, objektets klasse, boksens kanter eller boksens vinkel. Lavere tab er bedre. Blå er batch 16, og orange er batch 24. Fuldt optrukne linjer viser fejl på træningsbillederne; stiplede linjer viser fejl på valideringsbillederne, som ikke bruges til at opdatere modellen. Tab er ikke en procent.

% De fuldt optrukne linjer viser træning; de stiplede viser validering.
lossKeys = {'box_loss', 'cls_loss', 'dfl_loss', 'angle_loss'};
lossTitles = {'Box loss', 'Classification loss', 'DFL loss', 'Angle loss'};
lossTables = cell(numel(runNames), 1);
for k = 1:numel(runNames)
    lossFile = fullfile(obbFolder, runNames{k}, 'training', 'results.csv');
    lossTables{k} = sortrows(readtable(lossFile, 'VariableNamingRule', 'preserve'), 'epoch');
end
lossGroups = {[1 2], [4 3]};
lossGroupTitles = {'Træning og validation: box loss og classification loss', ...
    'Træning og validation: angle loss og DFL loss'};
for lossGroup = 1:numel(lossGroups)
figure('Color', 'w', 'Position', [100 100 1160 500]);
if exist('theme', 'file'), theme('light'); end
lossLayout = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
lossColors = [0.00 0.30 0.70; 0.85 0.25 0.00];
for component = lossGroups{lossGroup}
    lossAxes = nexttile(lossLayout);
    hold(lossAxes, 'on');
    for k = 1:numel(runNames)
        lossTable = lossTables{k};
        plot(lossAxes, lossTable.epoch, lossTable.(['train/' lossKeys{component}]), ...
            '-', 'Color', lossColors(k, :), 'LineWidth', 1.6, ...
            'DisplayName', sprintf('Batch %d - training', batchSizes(k)));
        plot(lossAxes, lossTable.epoch, lossTable.(['val/' lossKeys{component}]), ...
            '--', 'Color', lossColors(k, :), 'LineWidth', 1.6, ...
            'DisplayName', sprintf('Batch %d - validation', batchSizes(k)));
    end
    title(lossAxes, lossTitles{component});
    xlabel(lossAxes, 'Epoche');
    ylabel(lossAxes, 'Loss (lavere er bedre)');
    xlim(lossAxes, [1 max(cellfun(@(t) max(t.epoch), lossTables))]);
    grid(lossAxes, 'on');
end
title(lossLayout, lossGroupTitles{lossGroup});
lossLegend = legend(lossAxes, 'Orientation', 'horizontal', 'NumColumns', 2);
lossLegend.Layout.Tile = 'south';
end

% Box loss og classification loss vises i den første figur; angle loss og DFL loss vises separat i den næste figur. Læs for eksempel box loss: I starten falder begge linjer hurtigt, så modellen bliver bedre på både trænings- og valideringsbilleder. Senere falder træningstabet videre, mens valideringstabet flader ud. Yderligere epoker giver derfor mindre forbedring på valideringssættet. Batch 16 og 24 følger næsten samme forløb. Afstanden mellem linjerne er ikke i sig selv bevis på overfitting; billederne behandles også forskelligt under træning og validering. Der ses ikke en vedvarende stigning i valideringstabene. Loss og mAP måler forskellige ting: batch 16 vælges fortsat ud fra den højeste validerings-mAP50–95.

%% mAP efter hver træningsepoke

% Kurverne viser batch 16 og 24 på samme valideringssæt. Maksimum markeres for hver batch; den højeste mAP50–95 vælger modellen til de følgende grafer.

figure('Color', 'w', 'Position', [100 100 900 480]);
if exist('theme', 'file'), theme('light'); end
hold on;
mapColors = [0.00 0.30 0.70; 0.85 0.25 0.00];
for k = 1:numel(runNames)
    trainingMap = trainingMaps{k};
    plot(trainingMap.epoch, 100 * trainingMap.map50_95, '-o', ...
        'Color', mapColors(k, :), 'LineWidth', 1.5, 'MarkerSize', 3, ...
        'DisplayName', sprintf('Batch %d (bedst %.3f %%, epoche %d)', ...
        batchSizes(k), 100 * bestMaps(k), bestEpochs(k)));
    plot(bestEpochs(k), 100 * bestMaps(k), 's', 'MarkerSize', 9, ...
        'MarkerFaceColor', mapColors(k, :), 'MarkerEdgeColor', 'w', ...
        'HandleVisibility', 'off');
end
xline(bestEpoch, '--', 'Color', [0.72 0.27 0.13], 'LineWidth', 1.4, ...
    'DisplayName', sprintf('Højeste mAP: batch %d, epoche %d, %.3f %%', ...
    selectedBatch, bestEpoch, 100 * bestMap));
xlabel('Epoche');
ylabel('mAP50-95 (%)');
xlim([1 max(cellfun(@(t) max(t.epoch), trainingMaps))]);
ylim([0 100]);
title('Validerings-mAP50-95 pr. epoche: batch 16 og 24');
legend('Location', 'southeast');
grid on;

%% Find det bedste tærskelpar

% Flere par kan give præcis samme F1. Vi vælger den højeste IoU blandt dem, så vi viser snittet gennem det strengeste overlapkrav med samme score. Ved en yderligere lighed vælges den laveste confidence.

peakF1 = max(gridData.f1);
peakRows = sortrows(gridData(gridData.f1 == peakF1, :), ...
    {'iou', 'confidence'}, {'descend', 'ascend'});
bestPair = peakRows(1, :);
bestIoU = bestPair.iou;
bestConfidence = bestPair.confidence;
fprintf('Valgt snit gennem maksimal F1 ved IoU %.2f og confidence %.2f. F1 = %.2f %%\n', ...
    bestIoU, bestConfidence, 100 * peakF1);
disp(peakRows(:, {'iou', 'confidence', 'precision', 'recall', 'f1'}));

% De grænser, der er valgt i denne models valideringsrapport.
validationReport = jsondecode(fileread(fullfile(csvFolder, 'analysis.json')));
reportIoU = validationReport.iou;
reportConfidence = validationReport.confidence;
reportPair = gridData(gridData.iou == reportIoU & gridData.confidence == reportConfidence, :);
assert(height(reportPair) == 1, 'Valideringens valgte par skal være med i griddet.');

%% Confidence-kurve ved fast IoU 0,50 for den bedste model

% Vælg eksplicit IoU 0.50, uanset hvor griddets globale F1-maksimum ligger.
fixedIoU = 0.50;
confidenceSlice = sortrows(gridData(abs(gridData.iou - fixedIoU) < 1e-9, :), ...
    'confidence');
assert(~isempty(confidenceSlice), 'Valideringsgriddet mangler IoU 0.50.');
[fixedPeakF1, fixedBestIndex] = max(confidenceSlice.f1);
fixedBestConfidence = confidenceSlice.confidence(fixedBestIndex);
plotScores(confidenceSlice.confidence, confidenceSlice, fixedBestConfidence, ...
    'Confidence-treshold', sprintf('Confidence varieret ved fast IoU %.2f (batch %d)', ...
    fixedIoU, selectedBatch));
fprintf('Batch %d ved IoU %.2f: bedste F1 = %.3f %% ved confidence %.2f\n', ...
    selectedBatch, fixedIoU, 100 * fixedPeakF1, fixedBestConfidence);

%% Observationer fra valideringssættet

% Ved et lavere overlapkrav kan flere bokse tælle som korrekte fund. Derfor beskriver maksimum i heatmappet de bedste tal inden for det afprøvede grid. Valgte IoU og confidence læses fra den gemte valideringsrapport for den bedste model. Tabellen viser, hvordan den bedste confidence kan flytte sig, når kravet til overlap øges. Målingerne i denne tabel kommer fra valideringssættet.

selectedIoUs = unique(gridData.iou);
bestByIoU = gridData([], :);
for iou = unique(selectedIoUs)'
    row = gridData(gridData.iou == iou, :);
    [~, bestIndex] = max(row.f1);
    bestByIoU = [bestByIoU; row(bestIndex, :)];
end
disp(bestByIoU(:, {'iou', 'confidence', 'precision', 'recall', 'f1'}));
fprintf('Valideringens par er IoU %.2f og confidence %.2f. F1 på valideringssættet er %.2f %%\n', ...
    reportIoU, reportConfidence, 100 * reportPair.f1);


function plotScores(x, data, selected, xLabel, plotTitle)
% Brug de samme farver og akser i begge snit gennem griddet.
figure('Color', 'w', 'Position', [100 100 820 450]);
if exist('theme', 'file'), theme('light'); end
hold on;
plot(x, 100 * data.precision, '-o', 'Color', [0.21 0.42 0.64], ...
    'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Precision');
plot(x, 100 * data.recall, '-o', 'Color', [0.72 0.42 0.10], ...
    'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Recall');
plot(x, 100 * data.f1, '-o', 'Color', [0.09 0.39 0.30], ...
    'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'F1');
xline(selected, '--', 'Color', [0.32 0.39 0.42], 'LineWidth', 1.4, ...
    'DisplayName', sprintf('Valgt treshold %.2f', selected));
xlim([0 1]);
ylim([0 104]);
yticks(0:20:100);
ytickformat('%.0f%%');
xlabel(xLabel);
ylabel('Score');
title(plotTitle);
grid on;
legend('Location', 'southoutside', 'Orientation', 'horizontal');
end


%% Heatmap over alle IoU- og confidence-kombinationer

% Griddet viser samlet F1. Den hvide markering er det par, der bruges i de to snit. Den orange firkant er parret fra den valgte models valideringsrapport.

ious = unique(gridData.iou);
confidences = unique(gridData.confidence);
assert(height(gridData) == numel(ious) * numel(confidences) && ...
    height(unique(gridData(:, {'iou', 'confidence'}))) == height(gridData), ...
    'CSV-filen skal indeholde præcis én række for hvert tærskelpar.');

[~, iouIndex] = ismember(gridData.iou, ious);
[~, confidenceIndex] = ismember(gridData.confidence, confidences);
f1Map = nan(numel(ious), numel(confidences));
f1Map(sub2ind(size(f1Map), iouIndex, confidenceIndex)) = 100 * gridData.f1;

figure('Color', 'w', 'Position', [100 100 1040 640]);
if exist('theme', 'file'), theme('light'); end
imagesc(f1Map);
axis xy;
colormap(parula);
clim([0 100]);
colorScale = colorbar;
colorScale.Label.String = 'Samlet F1 (%)';
xticks(1:numel(confidences));
xticklabels(compose('%g', confidences));
xtickangle(45);
yticks(1:numel(ious));
yticklabels(compose('%.2f', ious));
xlabel('Confidence-treshold');
ylabel('Roteret IoU-treshold');
title('F1 for alle tærskelpar på valideringssættet');
hold on;
plot(find(confidences == bestConfidence), find(ious == bestIoU), 'wo', ...
    'MarkerSize', 11, 'LineWidth', 2, 'DisplayName', 'Højeste F1');
plot(find(confidences == reportConfidence), find(ious == reportIoU), 's', ...
    'Color', [1 0.55 0.30], 'MarkerSize', 12, 'LineWidth', 2, 'DisplayName', 'Valgt i valideringen');
legend('Location', 'southoutside', 'Orientation', 'horizontal');

%% F1 ved alle IoU-grænser
figure('Color', 'w', 'Position', [100 100 820 450]);
if exist('theme', 'file'), theme('light'); end
hold on;
markers = {'-o', '-s', '-^'};
for k = 1:numel(ious)
    row = sortrows(gridData(gridData.iou == ious(k), :), 'confidence');
    plot(row.confidence, 100 * row.f1, markers{k}, ...
        'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', sprintf('IoU %.2f', ious(k)));
end
xline(reportConfidence, '--', 'Color', [0.32 0.39 0.42], ...
    'DisplayName', sprintf('Valgt confidence %.2f', reportConfidence));
xlim([0 1]);
ylim([0 104]);
yticks(0:20:100);
ytickformat('%.0f%%');
xlabel('Confidence-treshold');
ylabel('F1');
title('F1-score som funktion af confidence-threshold ved tre IoU-grænser');
grid on;
legend('Location', 'southoutside', 'Orientation', 'horizontal');

%% Precision, recall og F1 for hver IoU-treshold
figure('Color', 'w', 'Position', [100 100 1040 450]);
if exist('theme', 'file'), theme('light'); end
panels = tiledlayout(1, numel(ious), 'TileSpacing', 'compact', 'Padding', 'compact');
scoreColors = [0.21 0.42 0.64; 0.72 0.42 0.10; 0.09 0.39 0.30];
for k = 1:numel(ious)
    ax = nexttile(panels);
    row = sortrows(gridData(gridData.iou == ious(k), :), 'confidence');
    colororder(ax, scoreColors);
    plot(ax, row.confidence, 100 * row{:, {'precision', 'recall', 'f1'}}, ...
        '-o', 'LineWidth', 1.6, 'MarkerSize', 3);
    xline(ax, reportConfidence, '--', 'Color', [0.32 0.39 0.42]);
    xlim(ax, [0 1]);
    ylim(ax, [0 104]);
    yticks(ax, 0:20:100);
    ytickformat(ax, '%.0f%%');
    title(ax, sprintf('IoU %.2f', ious(k)));
    grid(ax, 'on');
end
xlabel(panels, 'Confidence-treshold');
ylabel(panels, 'Score');
title(panels, 'Precision, recall og F1 på valideringssættet');
panelLegend = legend(ax, {'Precision', 'Recall', 'F1', ...
    sprintf('Valgt confidence %.2f', reportConfidence)}, 'Orientation', 'horizontal');
panelLegend.Layout.Tile = 'south';
