// 由生成的 OpenAPI 类型派生的常用别名。不要在这里手写与后端重复的结构。
import type { components } from './generated/schema';

type Schemas = components['schemas'];

export type ProjectSummary = Schemas['ProjectSummary'];
export type StepInfo = Schemas['StepInfo'];
export type StepStatus = StepInfo['status'];
export type PreviewInfo = Schemas['PreviewInfo'];
export type JobInfo = Schemas['JobInfo'];
export type OperatorInfo = Schemas['OperatorInfo'];
export type StepParams = Schemas['StepParams'];
export type RecentProject = Schemas['RecentProject'];
export type FsListing = Schemas['FsListing'];
export type FsEntry = Schemas['FsEntry'];
export type FsRoot = Schemas['FsRoot'];
export type ErrorBody = Schemas['ErrorBody'];
export type ErrorResponse = Schemas['ErrorResponse'];
export type LogLevel = Schemas['LogPayload']['level'];
export type SourcesInfo = Schemas['SourcesInfo'];
export type FrameList = Schemas['FrameList'];
export type FrameEntry = Schemas['FrameEntry'];
export type FrameQualityInfo = Schemas['FrameQualityInfo'];
export type QualityFlag = FrameQualityInfo['flags'][number];
export type FrameSelectionInfo = Schemas['FrameSelectionInfo'];
export type StarsInfo = Schemas['StarsInfo'];
export type FrameAlignmentInfo = Schemas['FrameAlignmentInfo'];
export type ResultsInfo = Schemas['ResultsInfo'];
export type ExportFileInfo = Schemas['ExportFileInfo'];
export type MaskStroke = Schemas['MaskStroke'];
export type PresetInfo = Schemas['PresetInfo'];
export type PresetExport = Schemas['PresetExport'];
export type CacheUsage = Schemas['CacheUsage'];
export type CalibrationInfo = Schemas['CalibrationInfo'];
export type ScenarioInfo = Schemas['ScenarioInfo'];
export type CacheScope = NonNullable<Schemas['CleanCacheRequest']['scope']>;
export type ReviewPolicy = NonNullable<ProjectSummary['review_policy']>;
export type MaskStrokeLabel = MaskStroke['label'];
export type MaskStrokesInfo = Schemas['MaskStrokesInfo'];
export type ExclusionStroke = Schemas['ExclusionStroke'];
export type ExclusionStrokeLabel = ExclusionStroke['label'];
export type GradientExclusionsInfo = Schemas['GradientExclusionsInfo'];
export type MeteorList = Schemas['MeteorList'];
export type MeteorEntry = Schemas['MeteorEntry'];
export type MeteorKind = MeteorEntry['kind'];
export type MeteorDecision = NonNullable<MeteorEntry['decision']>;
export type MeteorReviewInfo = Schemas['MeteorReviewInfo'];
export type MeteorEdit = Schemas['MeteorEdit'];
export type MeteorRefinementInfo = Schemas['MeteorRefinementInfo'];
export type ResultMeteor = Schemas['ResultMeteor'];
export type ResultPreviewRequest = Schemas['ResultPreviewRequest'];
export type ResultPreviewJob = Schemas['ResultPreviewJob'];

export type ProjectEvent =
  | Schemas['JobStartedEvent']
  | Schemas['JobFinishedEvent']
  | Schemas['StepStatusEvent']
  | Schemas['StepProgressEvent']
  | Schemas['LogEvent']
  | Schemas['MetricEvent']
  | Schemas['PreviewReadyEvent']
  | Schemas['UserInputEvent'];

export type PanoramaSettings = Schemas['PanoramaSettings'];
export type PanoramaInfo = Schemas['PanoramaInfo'];
export type PanoramaPreview = Schemas['PanoramaPreview'];
export type PanoramaProjection = NonNullable<PanoramaSettings['projection']>;
export type HorizonLevel = Schemas['HorizonLevel'];
export type HalphaSettings = Schemas['HalphaSettings'];
export type HalphaInfo = Schemas['HalphaInfo'];
export type HalphaPreviewRequest = Schemas['HalphaPreviewRequest'];
