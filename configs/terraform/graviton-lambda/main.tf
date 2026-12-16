# One short-lived arm64 (Graviton2) Lambda container function for the graviton-bench CPU benchmark (decision-models
# E06-H38), used because a service control policy denies the VPC an EC2 instance needs in eu-north-1 of this account.
# A second service control policy then denied lambda:CreateFunction in eu-north-1, so the region is a variable (Make: GRAVITON_LAMBDA_REGION).
# The same SCP denied it in eu-west-1, so the AWS profile is a variable too (Make: GRAVITON_LAMBDA_PROFILE).
# Apply and destroy only through the Makefile: make graviton_lambda_up / make graviton_lambda_down.
# Two applies: create_function=false creates the ECR repository only; after the image push, create_function=true
# with image_uri creates the role, the log group and the function. State and .terraform stay local (ignored by git).

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

variable "region" {
  type        = string
  description = "AWS region of every resource"
}

variable "profile" {
  type        = string
  description = "AWS CLI profile of the account that holds every resource"
}

variable "create_function" {
  type    = bool
  default = false
}

variable "image_uri" {
  type        = string
  default     = ""
  description = "Image in the graviton-bench repository, <repository_url>:<tag>; used when create_function is true"
}

variable "memory_size" {
  type    = number
  default = 3538
}

variable "expiry" {
  type        = string
  description = "UTC time by which every resource must be destroyed (RFC 3339), written to the expiry tag"
  validation {
    condition     = can(formatdate("YYYY", var.expiry))
    error_message = "expiry must be an RFC 3339 UTC time such as 2026-12-15T18:00:00Z."
  }
}

locals {
  name = "graviton-bench"
  tags = { Name = local.name, purpose = "benchmark", expiry = var.expiry }
}

provider "aws" {
  profile = var.profile
  region  = var.region
  default_tags {
    tags = local.tags
  }
}

resource "aws_ecr_repository" "bench" {
  name         = local.name
  force_delete = true
}

resource "aws_iam_role" "bench" {
  count = var.create_function ? 1 : 0
  name  = "${local.name}-lambda"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy_attachment" "basic" {
  count      = var.create_function ? 1 : 0
  role       = aws_iam_role.bench[0].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_cloudwatch_log_group" "bench" {
  count             = var.create_function ? 1 : 0
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 1
}

resource "aws_lambda_function" "bench" {
  count         = var.create_function ? 1 : 0
  function_name = local.name
  role          = aws_iam_role.bench[0].arn
  package_type  = "Image"
  image_uri     = var.image_uri
  architectures = ["arm64"]
  memory_size   = var.memory_size
  timeout       = 900
  ephemeral_storage {
    size = 2048
  }
  depends_on = [aws_iam_role_policy_attachment.basic, aws_cloudwatch_log_group.bench]
}

output "repository_url" {
  value = aws_ecr_repository.bench.repository_url
}

output "function_name" {
  value = one(aws_lambda_function.bench[*].function_name)
}

output "memory_size" {
  value = one(aws_lambda_function.bench[*].memory_size)
}

output "image_uri" {
  value = one(aws_lambda_function.bench[*].image_uri)
}

output "expiry" {
  value = var.expiry
}
