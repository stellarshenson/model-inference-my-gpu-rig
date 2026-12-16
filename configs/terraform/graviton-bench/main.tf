# One short-lived Graviton instance for the graviton-bench CPU benchmark (decision-models E06-H38).
# Apply and destroy only through the Makefile: make graviton_bench_up / make graviton_bench_down.
# State and .terraform stay local (ignored by git).

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

variable "instance_type" {
  type    = string
  default = "t4g.medium"
}

variable "ingress_cidr" {
  type        = string
  description = "Source CIDR allowed to reach tcp 22"
  validation {
    condition     = can(cidrhost(var.ingress_cidr, 0))
    error_message = "ingress_cidr must be a CIDR such as 203.0.113.7/32."
  }
}

variable "expiry" {
  type        = string
  description = "Absolute UTC self-termination deadline (RFC 3339); the Makefile keeps it fixed while the instance exists"
  validation {
    condition     = can(formatdate("YYYY", var.expiry))
    error_message = "expiry must be an RFC 3339 UTC time such as 2026-12-15T14:00:00Z."
  }
}

locals {
  tags = { Name = "graviton-bench", purpose = "benchmark", expiry = var.expiry }
}

provider "aws" {
  profile = "delaval-dev-saml"
  region  = "eu-north-1"
  default_tags {
    tags = local.tags
  }
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"]
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-arm64-server-*"]
  }
  filter {
    name   = "architecture"
    values = ["arm64"]
  }
}

# eu-north-1 of this account has no default VPC, so the smallest public network is part of this configuration
resource "aws_vpc" "bench" {
  cidr_block = "10.250.0.0/24"
}

resource "aws_internet_gateway" "bench" {
  vpc_id = aws_vpc.bench.id
}

resource "aws_subnet" "bench" {
  vpc_id            = aws_vpc.bench.id
  cidr_block        = "10.250.0.0/24"
  availability_zone = "eu-north-1a"
}

resource "aws_route_table" "bench" {
  vpc_id = aws_vpc.bench.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.bench.id
  }
}

resource "aws_route_table_association" "bench" {
  subnet_id      = aws_subnet.bench.id
  route_table_id = aws_route_table.bench.id
}

resource "aws_security_group" "bench" {
  name   = "graviton-bench"
  vpc_id = aws_vpc.bench.id
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ingress_cidr]
  }
  # outbound for apt and PyPI
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_key_pair" "bench" {
  key_name   = "graviton-bench"
  public_key = file(pathexpand("~/.ssh/graviton-bench.pub"))
}

resource "aws_instance" "bench" {
  ami                                  = data.aws_ami.ubuntu.id
  instance_type                        = var.instance_type
  subnet_id                            = aws_subnet.bench.id
  vpc_security_group_ids               = [aws_security_group.bench.id]
  key_name                             = aws_key_pair.bench.key_name
  associate_public_ip_address          = true
  instance_initiated_shutdown_behavior = "terminate"
  volume_tags                          = local.tags

  credit_specification {
    cpu_credits = "unlimited"
  }

  root_block_device {
    volume_size           = 30
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  metadata_options {
    http_tokens = "required"
  }

  # Self-termination that does not depend on the workstation: the absolute deadline is stored on disk at first boot
  # and a systemd unit re-arms "shutdown -h" from it at every boot, so the stop and start of the resize keep it.
  user_data = <<-EOT
    #!/bin/bash
    set -eu
    mkdir -p /var/lib/graviton-bench
    echo '${var.expiry}' > /var/lib/graviton-bench/deadline
    cat > /usr/local/sbin/graviton-bench-deadline <<'EOF'
    #!/bin/bash
    set -eu
    left=$(( ($(date -u -d "$(cat /var/lib/graviton-bench/deadline)" +%s) - $(date -u +%s)) / 60 ))
    if [ "$left" -le 0 ]; then exec shutdown -h now; fi
    exec shutdown -h "+$left"
    EOF
    chmod 755 /usr/local/sbin/graviton-bench-deadline
    cat > /etc/systemd/system/graviton-bench-deadline.service <<'EOF'
    [Unit]
    Description=Arm the graviton-bench self-termination deadline
    [Service]
    Type=oneshot
    ExecStart=/usr/local/sbin/graviton-bench-deadline
    [Install]
    WantedBy=multi-user.target
    EOF
    systemctl daemon-reload
    systemctl enable --now graviton-bench-deadline.service
  EOT

  lifecycle {
    # a newer Canonical AMI between the build apply and the resize apply must not replace the instance
    ignore_changes = [ami]
  }
}

output "instance_id" {
  value = aws_instance.bench.id
}

output "public_ip" {
  value = aws_instance.bench.public_ip
}

output "instance_type" {
  value = aws_instance.bench.instance_type
}

output "launch_time" {
  value = data.aws_instance.bench.launch_time
}

output "expiry" {
  value = var.expiry
}

# launch_time is not an attribute of the aws_instance resource; EC2 resets it at every start
data "aws_instance" "bench" {
  instance_id = aws_instance.bench.id
}
