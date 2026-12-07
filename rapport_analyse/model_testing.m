%% Batch 16 test metrics

repoRoot = fileparts(fileparts(mfilename('fullpath')));
reportFile = fullfile(repoRoot, 'data', 'reports', 'parent-upstream-20261206', ...
    'analysis_files', 'batch16', 'test', 'analysis.json');
assert(isfile(reportFile), 'Lokal testrapport mangler: %s.', reportFile);
testReport = jsondecode(fileread(reportFile));
assert(strcmp(testReport.split, 'test'), 'Vælg en rapport fra test-splittet.');
assert(strcmp(testReport.provenance.model_sha256, ...
    'ed79f2371fece99f93efed1bfc7b4d522b1689eac0151eceef3ae483249d3318'), ...
    'Testrapporten skal bruge rapportens batch 16-checkpoint.');

testClasses = ["parcel"; "label"; "barcode"];
testCounts = zeros(numel(testClasses) + 1, 3);
for k = 1:numel(testClasses)
    testClass = testReport.classes.(char(testClasses(k)));
    testCounts(k, :) = [testClass.tp, testClass.fp, testClass.fn];
end
testCounts(end, :) = sum(testCounts(1:end-1, :), 1);
testTP = testCounts(:, 1);
testFP = testCounts(:, 2);
testFN = testCounts(:, 3);
testMetrics = table([testClasses; "Samlet (micro)"], testTP + testFN, testTP, testFP, testFN, ...
    100 * testTP ./ max(testTP + testFP, 1), ...
    100 * testTP ./ max(testTP + testFN, 1), ...
    200 * testTP ./ max(2 * testTP + testFP + testFN, 1), ...
    'VariableNames', {'Klasse', 'Annoteringer', 'TP', 'FP', 'FN', ...
    'Precision_pct', 'Recall_pct', 'F1_pct'});
fprintf('Batch 16 · %d testbilleder · confidence %.2f · polygon-IoU %.2f\n', ...
    testReport.image_count, testReport.confidence, testReport.iou);
fprintf('Gennemsnitlig polygon-IoU for korrekte matches: %.2f %%\n', ...
    100 * testReport.mean_matched_iou);
disp(testMetrics);

testMetricValues = testMetrics{1:numel(testClasses), ...
    {'Precision_pct', 'Recall_pct', 'F1_pct'}}.';
figure('Color', 'w', 'Position', [100 100 780 460]);
testMetricBars = bar(testMetricValues, 'grouped');
testClassColors = [0.00 0.40 0.70; 0.77 0.33 0.06; 0.35 0.26 0.57];
for k = 1:numel(testMetricBars)
    testMetricBars(k).FaceColor = testClassColors(k, :);
    testMetricBars(k).EdgeColor = 'none';
end
xticks(1:3);
xticklabels({'Precision', 'Recall', 'F1'});
ylim([0 105]);
yticks(0:20:100);
ytickformat('%.0f%%');
ylabel('Score [%]');
title('Precision, recall og F1-score pr. klasse (batch 16)');
legend(testClasses, 'Location', 'southoutside', 'Orientation', 'horizontal');
grid on;

testMatrixClasses = [testClasses; "background"];
testMatrix = zeros(numel(testMatrixClasses));
for r = 1:numel(testMatrixClasses)
    testReference = testReport.confusion.(char(testMatrixClasses(r)));
    for c = 1:numel(testMatrixClasses)
        testMatrix(r, c) = testReference.(char(testMatrixClasses(c)));
    end
end
figure('Color', 'w', 'Position', [100 100 650 510]);
testHeatmap = heatmap(testMatrixClasses, testMatrixClasses, testMatrix, ...
    'Colormap', parula, 'CellLabelFormat', '%d', 'ColorbarVisible', 'off');
testHeatmap.XLabel = 'Forudsagt klasse';
testHeatmap.YLabel = 'Annoteret klasse';
testHeatmap.Title = sprintf('Confusion matrix på test-splittet (confidence %.2f, IoU %.2f)', ...
    testReport.confidence, testReport.iou);

testIoU = struct2table(testReport.iou_sensitivity);
disp(testIoU(:, {'iou', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1'}));
