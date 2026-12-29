locals {
  function_name = "${var.project}-api"
  # "eu.anthropic.claude-sonnet-4-6" -> "anthropic.claude-sonnet-4-6"
  base_model = replace(var.llm_model, "/^(eu|us|apac|global)\\./", "")
}

resource "random_password" "api_key" {
  length  = 40
  special = false
}

# --------------------------------------------------------------------------- IAM

resource "aws_iam_role" "lambda" {
  name = local.function_name
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Logs + the network interfaces a VPC function needs.
resource "aws_iam_role_policy_attachment" "vpc_access" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole"
}

# Least privilege: these two models and this one bucket's PDFs, nothing else.
resource "aws_iam_role_policy" "lambda" {
  name = "app"
  role = aws_iam_role.lambda.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "InvokeModels"
        Effect = "Allow"
        Action = ["bedrock:InvokeModel"]
        Resource = [
          # A geo (eu.*) profile routes to the model in several EU regions.
          "arn:aws:bedrock:*:${data.aws_caller_identity.current.account_id}:inference-profile/${var.llm_model}",
          "arn:aws:bedrock:*::foundation-model/${local.base_model}*",
          "arn:aws:bedrock:${var.region}::foundation-model/amazon.titan-embed-text-v2:0",
        ]
      },
      {
        Sid      = "MarketplaceModelSubscriptionCheck"
        Effect   = "Allow"
        Action   = ["aws-marketplace:ViewSubscriptions"]
        Resource = "*"
      },
      {
        Sid      = "ReadPdfsForCitationLinks"
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "${aws_s3_bucket.pdfs.arn}/raw/*"
      },
    ]
  })
}

# --------------------------------------------------------------------------- function

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.function_name}"
  retention_in_days = 14
}

resource "aws_lambda_function" "api" {
  function_name = local.function_name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = 1024
  timeout       = 90

  vpc_config {
    subnet_ids         = aws_subnet.main[*].id
    security_group_ids = [aws_security_group.lambda.id]
  }

  environment {
    variables = {
      DATABASE_URL        = local.database_url
      API_KEY             = random_password.api_key.result
      LLM_MODEL           = var.llm_model
      EMBED_PROVIDER      = "bedrock"
      PDF_BUCKET          = aws_s3_bucket.pdfs.bucket
      MAX_QUERIES_PER_DAY = tostring(var.max_queries_per_day)
    }
  }

  depends_on = [aws_cloudwatch_log_group.api, aws_iam_role_policy_attachment.vpc_access]
}

# Public HTTPS endpoint. Auth is the X-API-Key header, checked in the app, plus the
# app's daily query cap.
resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "NONE"
  cors {
    allow_origins = ["*"]
    allow_methods = ["GET", "POST"]
    allow_headers = ["content-type", "x-api-key"]
    max_age       = 3600
  }
}

# Since October 2025 a public function URL needs two resource-policy statements:
# lambda:InvokeFunctionUrl, and lambda:InvokeFunction limited to calls made via the URL.
resource "aws_lambda_permission" "url" {
  statement_id           = "FunctionUrlPublicAccess"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

# The second statement uses the AWS CLI, exactly as documented
# (`--invoked-via-function-url`), so it doesn't depend on provider-version support.
resource "terraform_data" "url_invoke_permission" {
  triggers_replace = [aws_lambda_function.api.arn, aws_lambda_function_url.api.function_url]
  provisioner "local-exec" {
    command = <<-EOT
      aws lambda remove-permission --region ${var.region} --function-name ${aws_lambda_function.api.function_name} --statement-id FunctionUrlInvokeFunction >/dev/null 2>&1 || true
      aws lambda add-permission --region ${var.region} --function-name ${aws_lambda_function.api.function_name} --statement-id FunctionUrlInvokeFunction --action lambda:InvokeFunction --principal '*' --invoked-via-function-url >/dev/null
    EOT
  }
}
