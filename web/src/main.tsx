import { createRoot } from 'react-dom/client';
import App from './App';
import './styles.css';

// Deliberately no <StrictMode>: its double-mount would fetch and parse the
// 13 MB lexicon twice on every dev reload.
createRoot(document.getElementById('root')!).render(<App />);
