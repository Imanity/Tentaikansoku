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

export type ProjectEvent =
  | Schemas['JobStartedEvent']
  | Schemas['JobFinishedEvent']
  | Schemas['StepStatusEvent']
  | Schemas['StepProgressEvent']
  | Schemas['LogEvent']
  | Schemas['MetricEvent']
  | Schemas['PreviewReadyEvent'];
