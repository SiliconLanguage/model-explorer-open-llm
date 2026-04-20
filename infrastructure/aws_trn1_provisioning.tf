# ---------------------------------------------------------------------------
# aws_trn1_provisioning.tf
# Terraform configuration for provisioning AWS Trainium (TRN1) and
# Inferentia2 (INF2) instances for distributed LLM inference.
#
# Prerequisites:
#   - Terraform >= 1.6
#   - AWS CLI >= 2.x configured with appropriate IAM permissions
#   - AWS provider >= 5.0
#
# Usage:
#   terraform init
#   terraform plan -out=tfplan
#   terraform apply tfplan
# ---------------------------------------------------------------------------

terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0.0"
    }
  }
}

# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

provider "aws" {
  region = var.aws_region
}

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

variable "aws_region" {
  description = "AWS region to deploy into."
  type        = string
  default     = "us-east-1"
}

variable "cluster_name" {
  description = "Name prefix for all resources in this cluster."
  type        = string
  default     = "llm-inference-cluster"
}

variable "instance_type" {
  description = "EC2 instance type. Use trn1.32xlarge for Trainium or inf2.48xlarge for Inferentia2."
  type        = string
  default     = "trn1.32xlarge"
}

variable "num_nodes" {
  description = "Number of instances in the cluster."
  type        = number
  default     = 2
}

variable "ami_id" {
  description = "Deep Learning AMI (Neuron) ID for the target region."
  type        = string
  # Obtain the latest ID with:
  # aws ec2 describe-images --owners amazon \
  #   --filters 'Name=name,Values=Deep Learning AMI Neuron*' \
  #   --query 'Images | sort_by(@, &CreationDate) | [-1].ImageId'
  default = "ami-0abcdef1234567890"
}

variable "key_name" {
  description = "Name of an existing EC2 key pair for SSH access."
  type        = string
  default     = "llm-cluster-key"
}

variable "vpc_id" {
  description = "VPC in which to launch instances."
  type        = string
}

variable "subnet_ids" {
  description = "List of subnet IDs (one per AZ) for the cluster."
  type        = list(string)
}

variable "allowed_cidr" {
  description = "CIDR block allowed to SSH into and call the inference API."
  type        = string
  default     = "10.0.0.0/8"
}

variable "volume_size_gb" {
  description = "Root EBS volume size in GiB."
  type        = number
  default     = 500
}

variable "docker_image" {
  description = "Container image URI for the inference service."
  type        = string
  default     = "llm-distributed:latest"
}

# ---------------------------------------------------------------------------
# Placement group – cluster strategy for minimal intra-node latency
# ---------------------------------------------------------------------------

resource "aws_placement_group" "cluster" {
  name     = "${var.cluster_name}-pg"
  strategy = "cluster"

  tags = {
    Name    = "${var.cluster_name}-placement-group"
    Project = var.cluster_name
  }
}

# ---------------------------------------------------------------------------
# Security group
# ---------------------------------------------------------------------------

resource "aws_security_group" "inference" {
  name        = "${var.cluster_name}-sg"
  description = "Security group for the LLM inference cluster."
  vpc_id      = var.vpc_id

  # SSH
  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  # vLLM OpenAI-compatible API
  ingress {
    description = "vLLM API"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  # Prometheus metrics scraping
  ingress {
    description = "Prometheus"
    from_port   = 9090
    to_port     = 9090
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }

  # Allow all traffic within the security group (intra-cluster communication)
  ingress {
    description = "Intra-cluster"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    self        = true
  }

  egress {
    description = "Allow all outbound"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name    = "${var.cluster_name}-sg"
    Project = var.cluster_name
  }
}

# ---------------------------------------------------------------------------
# IAM instance profile
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "inference" {
  name               = "${var.cluster_name}-role"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json

  tags = {
    Project = var.cluster_name
  }
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.inference.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy_attachment" "ecr_read" {
  role       = aws_iam_role.inference.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_iam_instance_profile" "inference" {
  name = "${var.cluster_name}-profile"
  role = aws_iam_role.inference.name
}

# ---------------------------------------------------------------------------
# Launch template
# ---------------------------------------------------------------------------

resource "aws_launch_template" "inference" {
  name_prefix   = "${var.cluster_name}-lt-"
  image_id      = var.ami_id
  instance_type = var.instance_type
  key_name      = var.key_name

  iam_instance_profile {
    name = aws_iam_instance_profile.inference.name
  }

  placement {
    group_name = aws_placement_group.cluster.name
  }

  network_interfaces {
    associate_public_ip_address = false
    security_groups             = [aws_security_group.inference.id]
    # Enable EFA (Elastic Fabric Adapter) for RDMA-based collective operations.
    # Remove or set to false if the instance type does not support EFA.
    interface_type = "efa"
  }

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = var.volume_size_gb
      volume_type           = "gp3"
      delete_on_termination = true
      encrypted             = true
    }
  }

  user_data = base64encode(templatefile("${path.module}/user_data.sh.tpl", {
    docker_image = var.docker_image
    cluster_name = var.cluster_name
  }))

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name    = "${var.cluster_name}-node"
      Project = var.cluster_name
    }
  }

  tags = {
    Project = var.cluster_name
  }
}

# ---------------------------------------------------------------------------
# Auto Scaling Group
# ---------------------------------------------------------------------------

resource "aws_autoscaling_group" "inference" {
  name                = "${var.cluster_name}-asg"
  desired_capacity    = var.num_nodes
  min_size            = 1
  max_size            = var.num_nodes * 2
  vpc_zone_identifier = var.subnet_ids

  launch_template {
    id      = aws_launch_template.inference.id
    version = "$Latest"
  }

  health_check_type         = "EC2"
  health_check_grace_period = 300

  tag {
    key                 = "Name"
    value               = "${var.cluster_name}-node"
    propagate_at_launch = true
  }

  tag {
    key                 = "Project"
    value               = var.cluster_name
    propagate_at_launch = true
  }
}

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

output "placement_group_name" {
  description = "Name of the EC2 placement group."
  value       = aws_placement_group.cluster.name
}

output "security_group_id" {
  description = "Security group ID for the inference cluster."
  value       = aws_security_group.inference.id
}

output "autoscaling_group_name" {
  description = "Name of the Auto Scaling Group."
  value       = aws_autoscaling_group.inference.name
}

output "launch_template_id" {
  description = "Launch template ID."
  value       = aws_launch_template.inference.id
}
