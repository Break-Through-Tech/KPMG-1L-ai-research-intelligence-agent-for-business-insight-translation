import {
	AppBar,
	Box,
	Button,
	Divider,
	IconButton,
	InputAdornment,
	Paper,
	Stack,
	TextField,
	Toolbar,
	Typography,
} from "@mui/material";
import MuiMarkdown from "mui-markdown";
import { type FormEvent, useEffect, useRef, useState } from "react";
import type React from "react";
import { Cascade, Reveal } from "react-awesome-reveal";
import ArrowUpwardIcon from "@mui/icons-material/North";

type Message = {
	role: "user" | "assistant";
	content: string;
};

const INTERRUPTED_MESSAGE = "AI is busy, please retry shortly";

const CHAT_HISTORY_KEY = "kpmg-ai-research-chat-history";

type ChatHistory = {
	userMessages: string[];
	responses: string[];
};

function loadChatHistory(): ChatHistory {
	try {
		const savedHistory = localStorage.getItem(CHAT_HISTORY_KEY);
		if (!savedHistory) {
			return { userMessages: [], responses: [] };
		}

		const parsed: unknown = JSON.parse(savedHistory);
		if (
			typeof parsed === "object" &&
			parsed !== null &&
			"userMessages" in parsed &&
			"responses" in parsed &&
			Array.isArray(parsed.userMessages) &&
			parsed.userMessages.every((message) => typeof message === "string") &&
			Array.isArray(parsed.responses) &&
			parsed.responses.every((message) => typeof message === "string")
		) {
			return {
				userMessages: parsed.userMessages,
				responses: parsed.responses,
			};
		}

		console.error("Saved chat history has an invalid format.");
	} catch (err) {
		console.error("Could not load saved chat history.", err);
	}

	return { userMessages: [], responses: [] };
}

export default function Chat() {
	const [input, setInput] = useState("");
	const [messages, setMessages] = useState<Message[]>([]);
	const [status, setStatus] = useState("");
	const [isStreaming, setIsStreaming] = useState(false);
	const [failedQuery, setFailedQuery] = useState<{
		query: string;
		history: Message[];
	} | null>(null);
	const [chatHistory, setChatHistory] = useState(loadChatHistory);

	useEffect(() => {
		try {
			localStorage.setItem(CHAT_HISTORY_KEY, JSON.stringify(chatHistory));
		} catch (err) {
			console.error("Could not save chat history.", err);
		}
	}, [chatHistory]);

	// Make request to Chat Backend. `history` is the conversation before this
	// query; the user message and an empty assistant message are appended to it.
	const sendQuery = async (query: string, history: Message[]) => {
		setIsStreaming(true);
		setFailedQuery(null);
		setStatus("Connecting...");
		setMessages([
			...history,
			{ role: "user", content: query },
			{ role: "assistant", content: "" },
		]);

		let interrupted = false;

		const handleEvent = (event: any) => {
			if (event.type === "chunk") {
				setMessages((prev) => {
					const updated = [...prev];
					const last = updated[updated.length - 1];
					updated[updated.length - 1] = {
						...last,
						content: last.content + event.content,
					};
					return updated;
				});
			} else if (event.type === "status") {
				setStatus(event.message);
			} else if (event.type === "error") {
				interrupted = true;
			}
		};

		try {
			const response = await fetch("http://localhost:8000/api/chat", {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify({ query, history }),
			});
	// Make request to Chat Backend
	const handleSend = (e: FormEvent<HTMLFormElement>) => {
		e.preventDefault();

		const sendMessage = async () => {
			const query = input.trim();
			if (!query) return;

			try {
				setInput("");

				const response = await fetch("http://localhost:8000/api/chat", {
					method: "POST",
					headers: {
						"Content-Type": "application/json",
					},
					body: JSON.stringify({
						query: input,
					}),
				});

			if (!response.ok || !response.body) {
				throw new Error(`HTTP error, Status: ${response.status}`);
			}

			// Parse stream response (events are separated by blank lines)
			const reader = response.body.getReader();
			const decoder = new TextDecoder();
			let buffer = "";
			let done = false;

			while (!done && !interrupted) {
				const { done: doneReading, value } = await reader.read();
				done = doneReading;
				buffer += decoder.decode(value, { stream: !done });

				const parts = buffer.split("\n\n");
				buffer = parts.pop() ?? "";
				for (const part of parts) {
					if (part.trim()) handleEvent(JSON.parse(part));
				}
			}
			if (buffer.trim() && !interrupted) handleEvent(JSON.parse(buffer));
		} catch (err) {
			console.error(err);
			interrupted = true;
		} finally {
			setStatus("");
			setIsStreaming(false);
			if (interrupted) setFailedQuery({ query, history });
		}
	};

	const handleSend = (e: React.FormEvent) => {
		e.preventDefault();
		const query = input.trim();
		if (!query || isStreaming) return;
		setInput("");
		sendQuery(query, messages);
	};

	const handleRetry = () => {
		if (!failedQuery || isStreaming) return;
		sendQuery(failedQuery.query, failedQuery.history);
	};

	const messagesEndRef = useRef<HTMLDivElement>(null);

	useEffect(() => {
		messagesEndRef.current?.scrollIntoView({
			behavior: "smooth",
			block: "end",
		});
	}, [messages.length]);

	return (
		<Stack sx={{ minHeight: "100dvh", width: "100%" }}>
			<AppBar position="fixed">
				<Toolbar>
					<Typography variant="h6">
						Krystal: KPMG AI Research Intelligence
					</Typography>
				</Toolbar>
			</AppBar>

			{/* Space for the fixed app bar */}
			<Toolbar />

			<Box
				sx={{
					width: "80%",
					mx: "auto",
					pt: "40px	",
					pb: "120px", // Space for the fixed input
				}}
			>
				{messages.map((msg, index) =>
					msg.role === "user" ? (
						<Paper
							ref={messagesEndRef}
							key={index}
							elevation={0}
							sx={{
								ml: "auto",
								width: "fit-content",
								backgroundColor: "secondary.main",
								p: 3,
								mb: 2,
								borderRadius: 25,
								scrollMarginBottom: "120px",
							}}
						>
							<Typography align="left" sx={{ color: "white" }}>
								{msg.content}
							</Typography>
						</Paper>
					) : (
						<Box
							sx={{
								textAlign: "left",
								width: "100%",
								marginBlock: 5,
								"& h1": { fontSize: "2.0rem", marginTop: 4 },
								"& h2": { fontSize: "1.75rem" },
								"& h3": { fontSize: "1.5rem" },
								"& h4": { fontSize: "1.1rem" },
								"& p, & li": {
									lineHeight: 1.8,
								},
								"& hr": {
									marginBlock: 4,
								},
							}}
						>
							<MuiMarkdown copiable>{msg.content}</MuiMarkdown>
						</Box>
					)
				)}

				{status && (
					<Reveal key={status} from="bottom">
						<Typography
							align="left"
							sx={{
								background:
									"linear-gradient(90deg, #777 0%, #777 35%, #aaa 50%, #777 65%, #777 100%)",
								backgroundSize: "200% 100%",
								backgroundClip: "text",
								WebkitBackgroundClip: "text",
								color: "transparent",
								width: "fit-content",
								animation: "shimmer 2s linear infinite",

								"@keyframes shimmer": {
									from: { backgroundPosition: "100% 0" },
									to: { backgroundPosition: "-100% 0" },
								},

								"@media (prefers-reduced-motion: reduce)": {
									animation: "none",
								},
							}}
						>
							{status}
						</Typography>
					</Reveal>
				)}

				{failedQuery && (
					<Stack direction="row" spacing={2} alignItems="center">
						<Typography color="error">{INTERRUPTED_MESSAGE}</Typography>
						<Button variant="outlined" onClick={handleRetry}>
							Retry
						</Button>
					</Stack>
				)}
			</Box>

			<Box
				component="form"
				onSubmit={handleSend}
				sx={{
					position: "fixed",
					bottom: 0,
					left: "10%",
					width: "80%",
					display: "flex",
					gap: 2,
					p: 2,
					boxSizing: "border-box",
					zIndex: 1100,
					bgcolor: "#f5f5ff",
				}}
			>
				<TextField
					fullWidth
					label="How can I help today?"
					value={input}
					onChange={(event) => setInput(event.target.value)}
					sx={{
						backgroundColor: "white",
					}}
					slotProps={{
						input: {
							endAdornment: (
								<InputAdornment position="end">
									<IconButton
										type="submit"
										variant="contained"
										disabled={isStreaming || !input}
										color="primary"
									>
										<ArrowUpwardIcon />
									</IconButton>
								</InputAdornment>
							),
						},
					}}
				></TextField>
			</Box>
		</Stack>
	);
}
